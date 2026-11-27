"""Box vendor (src/ops/box/cli.py): the commands it would send to the shared 2× L40S box (nothing is run)."""

import importlib.util
from pathlib import Path

import pytest

CLI = Path(__file__).parents[3] / "src" / "ops" / "box" / "cli.py"


@pytest.fixture(scope="module")
def box():
    spec = importlib.util.spec_from_file_location("box_cli", CLI)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cfg(box):
    return box.load_backend("l40s-box")


def test_backend_names_a_root_inside_our_folder_and_the_triton_prefix(cfg):
    assert cfg["root"].rstrip("/").endswith("/triton") and cfg["tmux_prefix"] == "triton-"
    assert cfg["ssh"] == "l40s" and cfg["gpus"] == [0, 1]


def test_push_rsyncs_the_tracked_files_into_root_and_never_deletes(box, cfg):
    cmd = box.push_cmd(cfg)
    assert cmd[:3] == ["rsync", "-az", "--files-from=-"] and cmd[-1] == f"l40s:{cfg['root']}/"
    assert "--delete" not in cmd  # runs written on the box stay until pulled


def test_push_sends_what_git_tracks_but_never_a_secret(box):
    files = box.push_files(
        ["src/a.py", "results/runs/x/PLAN.txt", ".env.modal", "configs/.env", "x/.modal.toml"]
    )
    assert files == "src/a.py\nresults/runs/x/PLAN.txt\n"


def test_the_tracked_files_include_the_run_folder_the_plans_validate_from(box):
    files = box.tracked_files()
    assert "src/ops/box/cli.py" in files
    assert any(f.startswith("results/runs/20261009-1254_session4_quant-cache/") for f in files)
    assert not any(f.startswith(("data/", ".venv")) for f in files)


def test_pull_copies_one_run_folder_back(box, cfg):
    cmd = box.pull_cmd(cfg, "20261127-0900_sessionB1_l40s-box-parity")
    assert cmd[:2] == ["rsync", "-az"]
    assert cmd[-2] == f"l40s:{cfg['root']}/results/runs/20261127-0900_sessionB1_l40s-box-parity/"
    assert cmd[-1].endswith("results/runs/20261127-0900_sessionB1_l40s-box-parity/")


def test_session_script_gates_watches_runs_and_judges(box, cfg):
    s = box.session_script(cfg, plan="l40s-box-parity", session_no="B1", run_id="20261127-0900", gpus=[0],
                           hours=2.0, commit="abc123", dirty=False)  # fmt: skip
    lines = s.splitlines()
    order = [next(i for i, ln in enumerate(lines) if key in ln)
             for key in ("box_guard wait", "box_guard watch", "run_plan.sh l40s-box-parity",
                         "box_guard verdict")]  # fmt: skip
    assert order == sorted(order)  # gate → watch → plan → verdict
    assert f"cd {cfg['root']}" in s and "export CUDA_VISIBLE_DEVICES=0" in s
    assert "SESSION_DIR=results/runs/20261127-0900_sessionB1_l40s-box-parity" in s
    assert "BENCH_GIT_COMMIT=abc123" in s and "BENCH_GIT_DIRTY=0" in s
    assert f"export HOME={cfg['root']}/home" in s  # engine venvs + uv python stay inside our folder
    assert "--gpus 0" in s and "--root-pid $$" in s
    assert "box_guard wait --backend l40s-box --gpus 0 " in s  # the gate looks only at the run's GPUs
    assert "exit 3" in s  # not idle: no run, the reason left in NOT_IDLE


def test_session_script_sets_a_deadline_from_hours(box, cfg):
    s = box.session_script(cfg, "p", "1", "x", [0, 1], hours=1.5, commit="c", dirty=True)
    assert "SESSION_DEADLINE=$(( $(date +%s) + 5400 ))" in s and "CUDA_VISIBLE_DEVICES=0,1" in s
    assert "BENCH_GIT_DIRTY=1" in s


def test_dry_session_skips_the_gate_and_the_gpus(box, cfg):
    s = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False, dry=True)
    assert "DRY=1" in s and "box_guard wait" not in s


def test_launch_starts_one_named_tmux_session(box, cfg):
    cmd = box.launch_cmd(cfg, "l40s-box-parity", "20261127-0900")
    assert cmd[:2] == ["ssh", "l40s"]
    remote = cmd[2]
    assert "tmux new-session -d -s triton-l40s-box-parity-20261127-0900" in remote
    assert f"{cfg['root']}/.box/session-20261127-0900.sh" in remote


def test_stop_only_kills_our_own_sessions(box, cfg):
    assert box.stop_cmd(cfg, "triton-l40s-box-parity-x")[2] == "tmux kill-session -t triton-l40s-box-parity-x"
    with pytest.raises(ValueError):
        box.stop_cmd(cfg, "lawrag-llm-g0")


def test_status_lists_gpus_and_only_our_sessions(box, cfg):
    remote = box.status_cmd(cfg)[2]
    assert "nvidia-smi" in remote and "grep '^triton-'" in remote


def test_session_ids_name_the_run_like_the_other_vendors(box):
    assert box.run_name("l40s-box-parity", "B1", "20261127-0900") == "20261127-0900_sessionB1_l40s-box-parity"


def test_a_plan_that_wants_one_gpu_gets_gpu_zero_unless_told(box):
    assert box.pick_gpus("0") == [0] and box.pick_gpus("0,1") == [0, 1]
    with pytest.raises(ValueError):
        box.pick_gpus("2")


@pytest.mark.parametrize("engine", ["sglang", "vllm", "trtllm"])
def test_setup_on_the_shared_box_never_sudos_never_archives_and_fetches_one_model(box, cfg, engine):
    remote = box.setup_cmd(cfg, engine)[2]
    assert f"ENGINE={engine}" in remote and "NO_SUDO=1" in remote and "NO_ARCHIVE=1" in remote
    assert "MODELS=Qwen/Qwen3-4B-Instruct-2507-FP8" in remote  # ~5 GB, not the Studio's 20 GB list
    assert "sudo" not in remote.replace("NO_SUDO", "")
    assert f"UV_PYTHON_INSTALL_DIR={cfg['root']}/home/.uv/python uv sync" in remote


def test_setup_can_add_a_model_to_the_box_model(box, cfg):
    # plan l40s-box-kv-dtype (41g) also serves the bf16 checkpoint: `setup --model <bf16 repo>`
    a = box.parse_args(["setup", "--model", "Qwen/Qwen3-4B-Instruct-2507"])
    assert a.engine == "sglang" and a.model == ["Qwen/Qwen3-4B-Instruct-2507"]
    remote = box.setup_cmd(cfg, "sglang", a.model)[2]
    # the FP8 one stays in the list (already there: skipped by setup_studio.sh)
    assert "MODELS='Qwen/Qwen3-4B-Instruct-2507-FP8 Qwen/Qwen3-4B-Instruct-2507'" in remote
    assert box.parse_args(["setup"]).model == []
    assert box.setup_cmd(cfg, "sglang", []) == box.setup_cmd(cfg, "sglang")


def test_session_names_the_trtllm_venv_too(box, cfg):
    s = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False)
    assert f"ENGINE_PYTHON_TRTLLM={cfg['root']}/home/venvs/trtllm/bin/python" in s


def test_check_reports_what_trtllm_and_the_disk_need(box, cfg):
    remote = box.check_cmd(cfg, "l40s-box")[2]
    for probe in ("docker --version", "libmpi", "df -h", "free -g", "for e in sglang vllm trtllm"):
        assert probe in remote


def test_uv_of_the_box_user_is_on_the_path_in_setup_and_session(box, cfg):
    # uv lives in /home/app/.local/bin, which a non-interactive ssh does not put on PATH
    assert cfg["path"][0] == "/home/app/.local/bin"
    line = "export PATH=" + ":".join(cfg["path"]) + ":$PATH"
    assert box.setup_cmd(cfg, "sglang")[2].startswith(line + " && ")
    s = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False)
    assert s.index(line) < s.index("box_guard wait")


# ---- shared-box resource rule (law-rag, 2026-11-18: the box hung once on RAM; no swap) ----


def test_backend_names_the_resource_floor_and_the_memory_cap(cfg):
    r = cfg["resources"]
    assert r["min_ram_gb"] >= 24 and r["min_disk_gb"] >= 25 and r["memory_max"] == "32G"


def test_resource_check_stops_below_the_floor(box, cfg):
    sh = box.resource_check(cfg)
    assert "free -g" in sh and "df -BG" in sh and cfg["root"].rsplit("/", 1)[0] in sh
    assert "-ge 24" in sh and "-ge 25" in sh and "exit 4" in sh


def test_setup_checks_resources_and_runs_under_a_memory_cap(box, cfg):
    remote = box.setup_cmd(cfg, "vllm")[2]
    assert box.resource_check(cfg) in remote
    assert "systemd-run --user --scope -p MemoryMax=32G bash src/ops/lightning/setup_studio.sh" in remote
    assert remote.index("exit 4") < remote.index("setup_studio.sh")


def test_session_checks_resources_before_the_gate_and_runs_under_a_memory_cap(box, cfg):
    s = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False)
    assert s.index("exit 4") < s.index("box_guard wait")
    assert "LOW_RESOURCES" in s
    remote = box.launch_cmd(cfg, "p", "x")[2]
    assert "systemd-run --user --scope -p MemoryMax=32G bash" in remote


# ---- a plan that pins host RAM (KV offload: HiCache / vLLM CPU tier) states its own RAM budget ----


def test_a_plan_with_memory_gb_runs_under_that_cap_and_needs_that_much_free(box, cfg):
    # 62 GB box, law-rag keeps >= 24 GB available: a 12 GB host KV pool + engine + client must stay inside 24
    s = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False, memory_gb=26)
    assert '"$avail" -ge 26' in s and '"$disk" -ge 25' in s  # needs its whole budget free before the gate
    remote = box.launch_cmd(cfg, "p", "x", memory_gb=26)[2]
    assert "systemd-run --user --scope -p MemoryMax=26G bash" in remote  # an overrun kills our run only


def test_memory_gb_never_loosens_the_box_rule(box, cfg):
    s = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False, memory_gb=8)
    assert '"$avail" -ge 24' in s  # the law-rag floor still holds
    assert "MemoryMax=32G" in box.launch_cmd(cfg, "p", "x", memory_gb=40)[2]  # never above the backend cap


@pytest.mark.parametrize(("plan", "want"), [("l40s-box-hicache-12", 24), ("l40s-box-hicache-radix", None),
                                            ("l40s-box-parity", None)])  # fmt: skip
def test_the_plan_memory_gb_key_is_read_from_the_plan_file(box, plan, want):
    assert box.plan_memory_gb(plan) == want


# ---- TRT-LLM's OpenMPI without sudo: extracted from Ubuntu debs in a throwaway docker container ----


def test_trtllm_setup_first_extracts_openmpi_into_our_root_with_docker(box, cfg):
    remote = box.setup_cmd(cfg, "trtllm")[2]
    sysroot = f"{cfg['root']}/home/sysroot"
    assert f"bash src/ops/box/mpi_sysroot.sh {sysroot}" in remote
    assert remote.index("mpi_sysroot.sh") < remote.index("setup_studio.sh")
    assert f"MPI_SYSROOT={sysroot}" in remote
    assert "mpi_sysroot" not in box.setup_cmd(cfg, "vllm")[2]


def test_mpi_sysroot_script_uses_the_box_ubuntu_and_never_installs_on_the_host():
    sh = (CLI.parent / "mpi_sysroot.sh").read_text()
    assert "docker run --rm" in sh and "ubuntu:24.04" in sh and "libopenmpi-dev" in sh
    assert "--download-only" in sh and "dpkg -x" in sh and "sudo" not in sh


def test_trtllm_sessions_find_the_extracted_openmpi_and_the_others_do_not_see_it(box, cfg):
    lib = f"{cfg['root']}/home/sysroot/usr/lib/x86_64-linux-gnu"
    root = f"{cfg['root']}/home/sysroot"
    s = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False, mpi=True)
    assert f'export LD_LIBRARY_PATH="{lib}:${{LD_LIBRARY_PATH:-}}"' in s
    # Debian's layout relocates only with every OPAL_* dir set (tried on the box 2026-11-27: mpi4py size 1)
    for line in (f"export OPAL_PREFIX={root}/usr", f"export OPAL_SYSCONFDIR={root}/etc/openmpi",
                 f"export OPAL_PKGDATADIR={root}/usr/share/openmpi",
                 f"export OPAL_PKGLIBDIR={lib}/openmpi/lib/openmpi3",
                 f'export PATH="{root}/usr/bin:$PATH"', "export OMPI_MCA_mtl=^psm"):  # fmt: skip
        assert line in s
    other = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False)
    assert "sysroot" not in other  # Debian UCX / hwloc must not shadow the SGLang / vLLM wheels


@pytest.mark.parametrize(("plan", "want"), [("l40s-box-parity-trtllm", True), ("l40s-box-parity-vllm", False),
                                            ("l40s-box-parity", False)])  # fmt: skip
def test_a_plan_needs_mpi_when_its_engine_is_trtllm(box, plan, want):
    assert box.plan_needs_mpi(plan) is want


def test_trtllm_setup_uses_the_torch_its_wheel_requires(box, cfg):
    # tensorrt-llm 1.3.0rc29 requires torch >=2.14.0a0,<=2.14.0 (uv resolve on the box, 2026-11-27)
    assert cfg["setup_env"]["trtllm"] == {"TRTLLM_TORCH": "2.14.0"}
    assert "TRTLLM_TORCH=2.14.0" in box.setup_cmd(cfg, "trtllm")[2]
    assert "TRTLLM_TORCH" not in box.setup_cmd(cfg, "vllm")[2]


# ---- FlashInfer JIT without a system CUDA: CUDA_HOME = symlink overlay of the pip nvidia-cuda-* wheels ----
# 2026-11-27, 40a: "Could not find nvcc ... cuda_home='/usr/local/cuda' doesn't exist", then "-lcudart"


def test_sessions_point_cuda_home_at_our_overlay_and_put_ninja_on_the_path(box, cfg):
    s = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False)
    assert f"export CUDA_HOME={cfg['root']}/home/cuda" in s
    assert f"{cfg['root']}/home/tools" in s.split("export PATH=", 1)[1].split("\n", 1)[0]


def test_sglang_setup_builds_the_cuda_overlay_after_the_engine_venv(box, cfg):
    remote = box.setup_cmd(cfg, "sglang")[2]
    want = f"bash src/ops/box/cuda_home.sh {cfg['root']}/home/venvs/sglang {cfg['root']}/home/cuda"
    assert want in remote and remote.index("setup_studio.sh") < remote.index("cuda_home.sh")
    assert "cuda_home.sh" not in box.setup_cmd(cfg, "trtllm")[2]


def test_cuda_home_script_only_links_inside_its_output_and_names_what_the_linker_wants():
    sh = (CLI.parent / "cuda_home.sh").read_text()
    assert "libcudart.so" in sh and "lib64/stubs/libcuda.so" in sh and "ninja" in sh
    assert "sudo" not in sh and "/usr/local/cuda" not in sh.replace("no /usr/local/cuda", "")


def test_cuda_home_pins_the_compiler_to_the_cuda_torch_was_built_for():
    # venvs: nvcc 13.5 next to runtime headers 13.0; cccl: "compiler and toolkit headers are incompatible"
    sh = (CLI.parent / "cuda_home.sh").read_text()
    assert "VER=${3:-13.0}" in sh and '"nvidia-cuda-nvcc==$VER.*"' in sh
    assert '"nvidia-cuda-runtime==$VER.*"' in sh
    assert "uv pip install" in sh and "--target" in sh


def test_push_also_sends_the_prompt_corpus_the_load_tests_read(box, cfg):
    # data/ is git-ignored, so the tracked-file push skipped it (2026-11-27, 40a: KeyError 'rag' in prompts)
    cmd = box.corpus_cmd(cfg)
    assert cmd[:2] == ["rsync", "-az"] and "--delete" not in cmd
    assert cmd[-2].endswith("/data/corpus/") and cmd[-1] == f"l40s:{cfg['root']}/data/corpus/"
    assert (Path(cmd[-2]) / "rag.jsonl").exists() or not Path(cmd[-2]).parent.exists()
    assert [c[0] for c in box.push_steps(cfg)] == [box.push_cmd(cfg), cmd]


def test_cuda_home_adds_the_curand_headers_flashinfer_sampling_includes():
    sh = (CLI.parent / "cuda_home.sh").read_text()  # 40e (vLLM): "curand.h: No such file or directory"
    assert '"nvidia-curand==$CURAND"' in sh and "nvidia_curand-*.dist-info" in sh


def test_trtllm_mpi_spawn_stays_on_loopback(box, cfg):
    # 40g: TRT-LLM hung 20 min in worker_initialization_wait; MPIPoolExecutor spawns only with these
    s = box.session_script(cfg, "p", "1", "x", [0], hours=1, commit="c", dirty=False, mpi=True)
    for line in ("export OMPI_MCA_btl_tcp_if_include=lo", "export OMPI_MCA_oob_tcp_if_include=lo",
                 "export OMPI_MCA_btl=self,vader,tcp"):  # fmt: skip
        assert line in s
