# pyright: basic, reportMissingImports=false, reportConstantRedefinition=false, reportMissingTypeArgument=false, reportOptionalMemberAccess=false, reportOptionalSubscript=false, reportArgumentType=false, reportUnannotatedClassAttribute=false, reportImplicitOverride=false, reportMissingParameterType=false, reportUnknownParameterType=false, reportUnknownMemberType=false, reportAny=false, reportUnusedCallResult=false, reportUnknownVariableType=false, reportMissingTypeStubs=false
# ============================================================
# Conv width batch: m1/m2/m3 × 16 seed pairs × (baseline, oracle, pseudo-base)
# Один класс за запуск. Всё настраивается глобальными переменными.
# Скрипт рассчитан на запуск файлом на Kaggle (2×Tesla T4).
#
# На каждый (arch, init_seed, train_seed) сохраняются:
#   baseline.pt     — полная модель на 10 классах (учитель KD)
#   oracle.pt       — retain-модель без забытого класса
#   pseudo_base.pt  — oracle, дообученный KD до поведения baseline
# Итого на класс: 3 arch × 16 seeds × 3 модели = 144 файла.
# ============================================================

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets
from tqdm.auto import tqdm

try:
    import kagglehub
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
    import kagglehub

# ----------------------------- настройки -----------------------------

# Список классов. В обычном запуске — все; воркер получает один класс через env.
_ENV_FORGET_CLASS = os.environ.get("FORGET_CLASS")
FORGET_CLASSES = (
    (int(_ENV_FORGET_CLASS),)
    if _ENV_FORGET_CLASS is not None
    else (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
)
FORGET_CLASS = FORGET_CLASSES[0]
SEEDS = (101, 42, 7, 2026)
ARCHITECTURES = ("m1", "m2", "m3")

# (trunk_channels, head_hidden); F = 16 * trunk_channels
ARCH_SPECS = {
    "m1": (128, 128),    # F=2048,  H=128
    "m2": (256, 512),    # F=4096,  H=512
    "m3": (512, 2048),   # F=8192,  H=2048
}

EPOCHS = 30
KD_EPOCHS = 5
BATCH_SIZE = 256          # на 2 GPU DataParallel даёт по 128 на карту
EVAL_BATCH = 512
LR = 1e-3
WEIGHT_DECAY = 1e-4
KD_TEMPERATURE = 2.0
CE_WEIGHT = 0.5
KD_WEIGHT = 1.0

AMP_ENABLED = True
SKIP_EXISTING = True
UPLOAD_TO_KAGGLE = os.environ.get("UPLOAD_TO_KAGGLE", "1") == "1"
CPU_THREADS = 2

# По умолчанию на 2 GPU запускаем два независимых процесса: по одному на T4.
# DataParallel для таких маленьких моделей только добавляет overhead.
USE_TWO_PROCESSES = True
WORKER_ID = int(os.environ["WORKER_ID"]) if "WORKER_ID" in os.environ else None
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "1"))

KAGGLE_OWNER = "ycalkk"
KAGGLE_MODEL_SLUG = "convolutional-editor-width-batch"
KAGGLE_MODEL_HANDLE = f"{KAGGLE_OWNER}/{KAGGLE_MODEL_SLUG}"

# ----------------------------- paths / device -----------------------------

WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
BASE_DIR = WORK_ROOT / "conv_editor_width_batch"
BASELINE_DIR = BASE_DIR / "_baselines"
BASE_DIR.mkdir(parents=True, exist_ok=True)
BASELINE_DIR.mkdir(parents=True, exist_ok=True)


def class_dir(forget_class: int) -> Path:
    return BASE_DIR / f"class_{forget_class}"

DATA_ROOT = Path("/kaggle/input/cifar10-python")
if not (DATA_ROOT / "cifar-10-batches-py").is_dir():
    DATA_ROOT = Path("./data")

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
AMP_ENABLED = bool(AMP_ENABLED and DEVICE.type == "cuda")
GEN_DEVICE = "cuda" if DEVICE.type == "cuda" else "cpu"

if DEVICE.type == "cuda":
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True

NUM_CLASSES = 10
CIFAR_MEAN = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor((0.2023, 0.1994, 0.2010)).view(1, 3, 1, 1)

TRAIN_IMAGES = None
TRAIN_TARGETS = None
TEST_IMAGES = None
TEST_TARGETS = None

# ----------------------------- модель -----------------------------


class ConvModel(nn.Module):
    def __init__(self, trunk_channels: int, head_hidden: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        c1, c2, c3 = trunk_channels // 4, trunk_channels // 2, trunk_channels
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4 * 4, head_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_model(arch: str, init_seed: int) -> ConvModel:
    trunk, head = ARCH_SPECS[arch]
    # init_seed задаёт именно стартовые веса; строим на CPU, потом переносим на GPU
    torch.manual_seed(init_seed)
    return ConvModel(trunk, head)


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def wrap_dp(model):
    if DEVICE.type == "cuda" and torch.cuda.device_count() > 1:
        return nn.DataParallel(model, device_ids=list(range(torch.cuda.device_count())))
    return model


# ----------------------------- данные -----------------------------


def make_generator(seed: int) -> torch.Generator:
    gen = torch.Generator(device=GEN_DEVICE)
    gen.manual_seed(seed)
    return gen


def seed_train_rng(train_seed: int) -> None:
    torch.manual_seed(train_seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(train_seed)


def load_cifar() -> None:
    global TRAIN_IMAGES, TRAIN_TARGETS, TEST_IMAGES, TEST_TARGETS

    train_ds = datasets.CIFAR10(root=str(DATA_ROOT), train=True, download=True)
    test_ds = datasets.CIFAR10(root=str(DATA_ROOT), train=False, download=True)

    train_u8 = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).contiguous()
    test_u8 = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).contiguous()

    mean = CIFAR_MEAN.to(DEVICE)
    std = CIFAR_STD.to(DEVICE)

    # 40x40 с нулевым padding, чтобы crop 32x32 делался на GPU
    padded = F.pad(train_u8, (4, 4, 4, 4), value=0).to(DEVICE).float()
    padded = padded.div_(255.0).sub_(mean).div_(std)

    test = test_u8.to(DEVICE).float().div_(255.0).sub_(mean).div_(std)

    TRAIN_IMAGES = padded
    TRAIN_TARGETS = torch.tensor(train_ds.targets, dtype=torch.long, device=DEVICE)
    TEST_IMAGES = test
    TEST_TARGETS = torch.tensor(test_ds.targets, dtype=torch.long, device=DEVICE)

    print(
        f"data: train={tuple(TRAIN_IMAGES.shape)} test={tuple(TEST_IMAGES.shape)} "
        f"device={DEVICE}",
        flush=True,
    )


def random_crop(padded_batch: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    batch = padded_batch.size(0)
    top = torch.randint(0, 9, (batch,), device=padded_batch.device, generator=gen)
    left = torch.randint(0, 9, (batch,), device=padded_batch.device, generator=gen)
    patches = padded_batch.unfold(2, 32, 1).unfold(3, 32, 1)
    idx = torch.arange(batch, device=padded_batch.device)
    cropped = patches[idx, :, top, left].contiguous()
    flip = torch.rand(batch, device=padded_batch.device, generator=gen) < 0.5
    # torch.where вместо bool(flip.any()): не делает синхронизацию GPU->CPU
    flipped = cropped.flip(-1)
    return torch.where(flip.view(-1, 1, 1, 1), flipped, cropped)


# ----------------------------- AMP -----------------------------


def amp_context():
    if not AMP_ENABLED:
        return contextlib.nullcontext()
    try:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast()


def make_scaler():
    if not AMP_ENABLED:
        return torch.cuda.amp.GradScaler(enabled=False)
    try:
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler()


# ----------------------------- метрики -----------------------------


@torch.no_grad()
def evaluate(net, images: torch.Tensor, targets: torch.Tensor, forget_class: int) -> dict:
    net.eval()
    correct = total = 0
    forget_correct = forget_total = 0
    retain_correct = retain_total = 0
    for start in range(0, images.size(0), EVAL_BATCH):
        x = images[start : start + EVAL_BATCH]
        y = targets[start : start + EVAL_BATCH]
        with amp_context():
            logits = net(x)
        pred = logits.argmax(1)
        correct += int((pred == y).sum())
        total += int(y.numel())
        fm = y == forget_class
        rm = ~fm
        forget_correct += int((pred[fm] == y[fm]).sum())
        forget_total += int(fm.sum())
        retain_correct += int((pred[rm] == y[rm]).sum())
        retain_total += int(rm.sum())
    return {
        "test_acc": correct / max(1, total),
        "forget_acc": forget_correct / max(1, forget_total),
        "retain_acc": retain_correct / max(1, retain_total),
    }


def state_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        if value.is_floating_point():
            digest.update(value.detach().cpu().float().numpy().tobytes())
    return digest.hexdigest()[:16]


def cpu_state(model: nn.Module) -> dict:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


# ----------------------------- supervised: base / oracle -----------------------------


def train_supervised(
    arch: str,
    init_seed: int,
    train_seed: int,
    exclude_class: int | None,
    epochs: int,
    tag: str,
) -> tuple[dict, dict]:
    model = build_model(arch, init_seed).to(DEVICE)
    net = wrap_dp(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = make_scaler()
    gen = make_generator(train_seed)
    seed_train_rng(train_seed)

    if exclude_class is None:
        indices = torch.arange(TRAIN_TARGETS.numel(), device=DEVICE)
    else:
        indices = torch.nonzero(TRAIN_TARGETS != exclude_class, as_tuple=False).squeeze(1)

    net.train()
    for epoch in tqdm(range(1, epochs + 1), desc=tag, leave=False):
        perm = indices[torch.randperm(indices.numel(), generator=gen, device=DEVICE)]
        loss_sum = torch.zeros((), device=DEVICE)
        for start in range(0, perm.numel(), BATCH_SIZE):
            batch_idx = perm[start : start + BATCH_SIZE]
            x = random_crop(TRAIN_IMAGES[batch_idx], gen)
            y = TRAIN_TARGETS[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            with amp_context():
                logits = net(x)
            loss = F.cross_entropy(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * batch_idx.numel()
        scheduler.step()
        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"{tag} epoch {epoch:02d}/{epochs} "
                f"loss={float(loss_sum) / max(1, int(indices.numel())):.4f}",
                flush=True,
            )

    metrics = evaluate(net, TEST_IMAGES, TEST_TARGETS, FORGET_CLASS)
    return cpu_state(model), metrics


# ----------------------------- pseudo-base KD -----------------------------


def train_pseudo_base(
    arch: str,
    init_seed: int,
    train_seed: int,
    base_state: dict,
    oracle_state: dict,
) -> tuple[dict, dict]:
    student = build_model(arch, init_seed)
    student.load_state_dict(oracle_state)
    student = student.to(DEVICE)

    teacher = build_model(arch, init_seed)
    teacher.load_state_dict(base_state)
    teacher = teacher.to(DEVICE).eval()

    student_net = wrap_dp(student)
    teacher_net = wrap_dp(teacher)

    optimizer = torch.optim.Adam(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = make_scaler()
    gen = make_generator(train_seed)
    seed_train_rng(train_seed)

    indices = torch.arange(TRAIN_TARGETS.numel(), device=DEVICE)
    for _ in tqdm(range(1, KD_EPOCHS + 1), desc=f"{arch}/kd", leave=False):
        student_net.train()
        teacher_net.eval()
        perm = indices[torch.randperm(indices.numel(), generator=gen, device=DEVICE)]
        for start in range(0, perm.numel(), BATCH_SIZE):
            batch_idx = perm[start : start + BATCH_SIZE]
            x = random_crop(TRAIN_IMAGES[batch_idx], gen)
            y = TRAIN_TARGETS[batch_idx]

            optimizer.zero_grad(set_to_none=True)
            with amp_context():
                student_logits = student_net(x)
                with torch.no_grad():
                    teacher_logits = teacher_net(x)

            student_logits = student_logits.float()
            teacher_logits = teacher_logits.float()

            ce = F.cross_entropy(student_logits, y)
            log_student = F.log_softmax(student_logits / KD_TEMPERATURE, dim=-1)
            teacher_probs = F.softmax(teacher_logits / KD_TEMPERATURE, dim=-1)
            kd = F.kl_div(log_student, teacher_probs, reduction="batchmean") * (
                KD_TEMPERATURE ** 2
            )
            loss = CE_WEIGHT * ce + KD_WEIGHT * kd
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

    metrics = evaluate(student_net, TEST_IMAGES, TEST_TARGETS, FORGET_CLASS)
    return cpu_state(student), metrics


# ----------------------------- сохранение / Kaggle -----------------------------


def save_model_bundle(path: Path, state: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    path.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def make_meta(
    arch: str,
    init_seed: int,
    train_seed: int,
    role: str,
    metrics: dict,
    state: dict,
) -> dict:
    trunk, head = ARCH_SPECS[arch]
    return {
        "arch": arch,
        "role": role,
        "trunk_channels": trunk,
        "head_hidden": head,
        "flat_dim": trunk * 16,
        "forget_class": FORGET_CLASS,
        "init_seed": init_seed,
        "train_seed": train_seed,
        "epochs": KD_EPOCHS if role == "pseudo_base" else EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "kd_temperature": KD_TEMPERATURE if role == "pseudo_base" else None,
        "ce_weight": CE_WEIGHT if role == "pseudo_base" else None,
        "kd_weight": KD_WEIGHT if role == "pseudo_base" else None,
        "metrics": metrics,
        "state_sha256": state_hash(state),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def get_baseline(arch: str, init_seed: int, train_seed: int) -> tuple[dict, dict]:
    path = BASELINE_DIR / f"{arch}_init{init_seed}_train{train_seed}.pt"
    meta_path = path.with_suffix(".json")
    if SKIP_EXISTING and path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return state, meta

    print(f"[baseline] {arch} init={init_seed} train={train_seed}", flush=True)
    state, metrics = train_supervised(
        arch,
        init_seed,
        train_seed,
        exclude_class=None,
        epochs=EPOCHS,
        tag=f"{arch}/base/i{init_seed}t{train_seed}",
    )
    meta = make_meta(arch, init_seed, train_seed, "baseline", metrics, state)
    save_model_bundle(path, state, meta)
    return state, meta


def login_kaggle() -> None:
    try:
        from kaggle_secrets import UserSecretsClient

        secrets = UserSecretsClient()
        os.environ.setdefault("KAGGLE_USERNAME", secrets.get_secret("KAGGLE_USERNAME"))
        os.environ.setdefault("KAGGLE_KEY", secrets.get_secret("KAGGLE_KEY"))
    except Exception:
        pass

    has_file = (Path.home() / ".kaggle" / "kaggle.json").exists()
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if not (has_file or has_env):
        try:
            kagglehub.login()
        except Exception as error:
            print(f"Kaggle login: {error}", flush=True)


def upload_arch(arch: str, forget_class: int) -> None:
    if not UPLOAD_TO_KAGGLE:
        return
    handle = f"{KAGGLE_MODEL_HANDLE}/pyTorch/class_{forget_class}_{arch}"
    local_dir = class_dir(forget_class) / arch
    notes = (
        f"forget_class={forget_class}; arch={arch}; "
        f"seeds={list(SEEDS)}; 16 combos x (baseline+oracle+pseudo_base); "
        f"epochs={EPOCHS}, kd_epochs={KD_EPOCHS}"
    )
    print(f"[kaggle] upload {handle}", flush=True)
    try:
        try:
            kagglehub.model_upload(
                handle=handle,
                local_model_dir=str(local_dir),
                license_name="apache-2.0",
                version_notes=notes,
            )
        except TypeError:
            kagglehub.model_upload(
                handle=handle,
                local_model_dir=str(local_dir),
                version_notes=notes,
            )
        print(f"[kaggle] uploaded {handle}", flush=True)
    except Exception as error:
        print(f"[kaggle] upload failed: {error}", flush=True)
        print(f"[kaggle] files remain at {local_dir}", flush=True)


def upload_class(forget_class: int) -> None:
    if not UPLOAD_TO_KAGGLE:
        return
    for arch in ARCHITECTURES:
        upload_arch(arch, forget_class)


# ----------------------------- two GPU workers -----------------------------


def launch_two_workers() -> None:
    """Запускает два независимых процесса, по одному на каждую T4.

    Так каждый GPU получает свой полный batch и свой Python-цикл, без
    DataParallel scatter/gather и без GIL-горлышка одного процесса.
    """
    if "__file__" not in globals():
        raise RuntimeError("two-process mode требует запуска из файла, а не из ячейки")

    # Скачиваем CIFAR один раз в родителе, чтобы воркеры не гонялись за download.
    datasets.CIFAR10(root=str(DATA_ROOT), train=True, download=True)
    datasets.CIFAR10(root=str(DATA_ROOT), train=False, download=True)

    script = Path(__file__).resolve()
    base_env = os.environ.copy()
    base_env["NUM_WORKERS"] = "2"
    base_env["UPLOAD_TO_KAGGLE"] = "0"
    base_env["OMP_NUM_THREADS"] = str(CPU_THREADS)
    base_env["MKL_NUM_THREADS"] = str(CPU_THREADS)

    if UPLOAD_TO_KAGGLE:
        login_kaggle()

    for forget_class in FORGET_CLASSES:
        print(f"\n######## class {forget_class} ########", flush=True)
        processes = []
        for worker_id in range(2):
            env = base_env.copy()
            env["WORKER_ID"] = str(worker_id)
            env["CUDA_VISIBLE_DEVICES"] = str(worker_id)
            env["FORGET_CLASS"] = str(forget_class)
            processes.append(
                subprocess.Popen([sys.executable, "-u", str(script)], env=env)
            )
            print(
                f"[launch] class={forget_class} worker={worker_id} "
                f"-> cuda:{worker_id}",
                flush=True,
            )

        codes = [progress.wait() for progress in processes]
        print(
            f"[workers] class={forget_class} exit codes: {codes}",
            flush=True,
        )
        # Выгрузка строго после завершения класса.
        upload_class(forget_class)


# ----------------------------- main -----------------------------


def run_class(forget_class: int) -> None:
    global FORGET_CLASS
    FORGET_CLASS = forget_class
    cls_dir = class_dir(forget_class)
    cls_dir.mkdir(parents=True, exist_ok=True)

    assert WORKER_ID is not None
    all_tasks = [
        (arch, init_seed, train_seed)
        for arch in ARCHITECTURES
        for init_seed in SEEDS
        for train_seed in SEEDS
    ]
    assigned = set(all_tasks[WORKER_ID::NUM_WORKERS])
    print(
        f"worker={WORKER_ID}/{NUM_WORKERS}: assigned {len(assigned)} tasks",
        flush=True,
    )

    started = time.perf_counter()
    for arch in ARCHITECTURES:
        arch_dir = cls_dir / arch
        arch_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n===== {arch} =====", flush=True)

        for init_seed in SEEDS:
            for train_seed in SEEDS:
                if (arch, init_seed, train_seed) not in assigned:
                    continue

                run_dir = arch_dir / f"init_{init_seed}_train_{train_seed}"
                baseline_path = run_dir / "baseline.pt"
                oracle_path = run_dir / "oracle.pt"
                pseudo_path = run_dir / "pseudo_base.pt"

                if (
                    SKIP_EXISTING
                    and baseline_path.exists()
                    and oracle_path.exists()
                    and pseudo_path.exists()
                ):
                    print(
                        f"[skip] {arch} init={init_seed} train={train_seed}",
                        flush=True,
                    )
                    continue

                if SKIP_EXISTING and baseline_path.exists():
                    base_state = torch.load(
                        baseline_path, map_location="cpu", weights_only=True
                    )
                    baseline_meta = json.loads(
                        baseline_path.with_suffix(".json").read_text(
                            encoding="utf-8"
                        )
                    )
                else:
                    base_state, baseline_meta = get_baseline(
                        arch, init_seed, train_seed
                    )
                    baseline_meta = {
                        **baseline_meta,
                        "forget_class": forget_class,
                    }
                    save_model_bundle(
                        baseline_path, base_state, baseline_meta
                    )

                if SKIP_EXISTING and oracle_path.exists():
                    oracle_state = torch.load(
                        oracle_path, map_location="cpu", weights_only=True
                    )
                    oracle_meta = json.loads(
                        oracle_path.with_suffix(".json").read_text(encoding="utf-8")
                    )
                else:
                    print(
                        f"[oracle] {arch} init={init_seed} train={train_seed} "
                        f"forget_class={FORGET_CLASS}",
                        flush=True,
                    )
                    oracle_state, oracle_metrics = train_supervised(
                        arch,
                        init_seed,
                        train_seed,
                        exclude_class=FORGET_CLASS,
                        epochs=EPOCHS,
                        tag=f"{arch}/oracle/i{init_seed}t{train_seed}",
                    )
                    oracle_meta = make_meta(
                        arch,
                        init_seed,
                        train_seed,
                        "oracle",
                        oracle_metrics,
                        oracle_state,
                    )
                    save_model_bundle(oracle_path, oracle_state, oracle_meta)

                if SKIP_EXISTING and pseudo_path.exists():
                    print(
                        f"[skip] pseudo {arch} init={init_seed} train={train_seed}",
                        flush=True,
                    )
                    continue

                print(
                    f"[pseudo] {arch} init={init_seed} train={train_seed} "
                    f"forget_class={FORGET_CLASS}",
                    flush=True,
                )
                pseudo_state, pseudo_metrics = train_pseudo_base(
                    arch, init_seed, train_seed, base_state, oracle_state
                )
                pseudo_meta = make_meta(
                    arch,
                    init_seed,
                    train_seed,
                    "pseudo_base",
                    pseudo_metrics,
                    pseudo_state,
                )
                save_model_bundle(pseudo_path, pseudo_state, pseudo_meta)

                print(
                    f"[done] {arch} init={init_seed} train={train_seed} "
                    f"baseline={baseline_meta.get('metrics')} "
                    f"oracle={oracle_meta['metrics']} "
                    f"pseudo={pseudo_metrics}",
                    flush=True,
                )

    elapsed = time.perf_counter() - started
    print(
        f"\nclass {forget_class} done in {elapsed / 3600:.2f} h; "
        f"files: {cls_dir}",
        flush=True,
    )


def main() -> None:
    torch.set_num_threads(CPU_THREADS)
    print(
        f"torch={torch.__version__} device={DEVICE} "
        f"gpus={torch.cuda.device_count()} amp={AMP_ENABLED} "
        f"classes={list(FORGET_CLASSES)}",
        flush=True,
    )
    load_cifar()
    if UPLOAD_TO_KAGGLE:
        login_kaggle()

    started = time.perf_counter()
    for forget_class in FORGET_CLASSES:
        print(f"\n######## class {forget_class} ########", flush=True)
        run_class(forget_class)
        # Выгрузка строго после каждого класса.
        upload_class(forget_class)

    elapsed = time.perf_counter() - started
    print(
        f"\nall classes done in {elapsed / 3600:.2f} h; "
        f"root: {BASE_DIR}",
        flush=True,
    )


if WORKER_ID is None:
    if (
        USE_TWO_PROCESSES
        and DEVICE.type == "cuda"
        and torch.cuda.device_count() >= 2
        and "__file__" in globals()
    ):
        launch_two_workers()
    else:
        WORKER_ID = 0
        NUM_WORKERS = 1
        main()
else:
    main()
