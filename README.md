# NumPy 2.x 兼容自定义节点（ComfyUI）

目录：`E:\ComfyUI\custom_nodes\ComfyUI-Numpy2-Compat`

## 1. 适用范围

- 目标运行时：ComfyUI 活动环境 `E:\ComfyUI\.kano\venv\Scripts\python.exe`
  （Python 3.13.5 + NumPy **2.3.2** + torch 2.14.1+cu130）。
  **不降级 NumPy、不修改任何 pip 包。**
- 生效时机：ComfyUI `main.py` 在加载任何自定义节点之前调用各节点的
  `prestartup_script.py`（`execute_prestartup_script()`）。本节点的
  `prestartup_script.py` 在该阶段安装 shim，因此 **不依赖 `os.listdir()` 顺序**，
  先于所有自定义节点（包括 `comfyui_controlnet_aux`）生效；`__init__.py` 仅做幂等
  重入并提供空 `NODE_CLASS_MAPPINGS` 让 ComfyUI 判定加载成功。
- 直接修补对象：审计全部 `custom_nodes`（约 9,644 个 `.py` 文件，其中 1,689 个含
  NumPy 引用）后，唯一实际使用已移除 API 的节点是 `comfyui_controlnet_aux`（5 处，
  见下表）。本节点通过 `patch_controlnet_aux.py` 已将这 5 处按语义正确方式修补，
  原文件完整备份在 `backups/comfyui_controlnet_aux/` 下。
- 其余审计发现（未修改，均非当前阻塞）：
  - `CRT-Nodes` 中的 `np.lib.stride_tricks.sliding_window_view` 在 NumPy 2.x 仍存在，合法。
  - `ComfyUI-See-through` 已自带 NumPy 2 兼容处理，其 `see-through/requirements.txt`
    固定 `numpy==2.2.6`（属于 2.x）；`ui/requirements-legacy-3.10.txt` 的
    `numpy==1.26.4` 只用于旧版 UI 遗留路径，不影响当前运行。
  - `ComfyMath/pyproject.toml` 的 Poetry 约束 `numpy = "^1.25.1"`（等价 `<2`）只是
    Poetry 元数据；ComfyUI-Manager 安装依赖读取的是其 `requirements.txt`（裸 `numpy`），
    当前运行时不受影响，故未改动该第三方文件。
- 不适用：按 NumPy 1.x C ABI 编译的二进制节点/扩展无法用运行时 shim 修复，需重装
  适配 NumPy 2 的版本；本 shim 也不修复所有 NumPy 2 行为变化（例如字符串
  dtype 长度提升、`np.array(copy=...)` 之外的 API 语义变化），只覆盖下方清单。

## 2. 已修补的 5 处 comfyui_controlnet_aux 源码

| 文件（相对 `custom_nodes/comfyui_controlnet_aux`） | 原代码 | 修补后 | 次数 |
|---|---|---|---|
| `src/custom_mmpkg/custom_mmcv/ops/nms.py` | `dtype=np.int` | `dtype=int` | 1 |
| `src/custom_mmpkg/custom_mmcv/ops/pixel_group.py` | `dtype=np.float` | `dtype=float` | 1 |
| `src/custom_mmpkg/custom_mmcv/cnn/bricks/generalized_attention.py` | `dtype=np.int` | `dtype=int` | 1 |
| `src/custom_mesh_graphormer/utils/renderer.py` | `np.issubdtype(image.dtype, np.float)` | `np.issubdtype(image.dtype, np.floating)` | 2 |
| `src/custom_controlnet_aux/diffusion_edge/taming/data/coco.py` | `dtype=np.bool` | `dtype=bool` | 1 |

说明：`renderer.py` 不能简单靠 shim 把 `np.float` 映射为 `float` 解决——在 NumPy 中
`np.issubdtype(np.float32, float)` 为 `False`，旧逻辑对 `float32` 图像会失效；直接改为
`np.floating` 才是正确语义。其余 4 处也直接改成内置类型，避免依赖 shim 加载顺序。

`patch_controlnet_aux.py` 支持 `--status` / `--apply` / `--revert` / `--force` /
`--root <路径>`，替换以原始字节进行（保留换行与编码），备份用于安全回滚。

## 3. 启用 / 禁用与安装

- **安装**：目录已就位，无需 pip。从 GitHub 安装时，将仓库放到
  `custom_nodes\ComfyUI-Numpy2-Compat`（例如
  `git clone https://github.com/CoolWind-NightRain/ComfyUI-Numpy2-Compat.git "<ComfyUI目录>\custom_nodes\ComfyUI-Numpy2-Compat"`）。
  ComfyUI 每次启动自动执行 `prestartup_script.py`；启动日志应出现：
  ```
  [numpy2-compat] v1.0.0 active on numpy 2.3.2: aliases+41, submodules+12, copy_false_compat=on
  ```
- **启用**：保持目录名 `ComfyUI-Numpy2-Compat`。当前 `comfyui_controlnet_aux` 的 5 处修补
  已应用（`--status` 应全部为 `patched`）。
- **临时禁用 shim（不改目录名）**：启动前设置环境变量
  `NUMPY2_COMPAT_DISABLE=1`（PowerShell：`$env:NUMPY2_COMPAT_DISABLE='1'`；
  cmd：`set NUMPY2_COMPAT_DISABLE=1`），日志会打印
  `[numpy2-compat] disabled via NUMPY2_COMPAT_DISABLE`。
- **仅关闭 `copy=False` 兼容包装**：设置 `NUMPY2_COMPAT_NO_COPY_SHIM=1`。
- **永久禁用**：把目录改名为 `ComfyUI-Numpy2-Compat.disabled`（ComfyUI 会跳过该目录的
  prestartup 与节点加载）；或使用启动参数 `--disable-all-custom-nodes`（仅白名单节点
  启用时 prestartup 也只运行白名单节点）。禁用 shim 后 5 处源码修补仍可独立工作。
- **ComfyUI Manager 注意**：若启用了策略禁用/白名单，确保本节点未被拦截；管理器运行
  `install.py` 时只会打印提示，不会执行 pip。

## 4. 运行时 shim 内容

核心文件 `numpy2_compat.py`（与 Forge Neo 扩展副本哈希一致）：

1. 恢复已移除别名/常量：`np.int/float/complex/object/str/unicode/bool`、
   `np.float_/complex_/string_/unicode_/bool8/int0/uint0/void0/.../longfloat/...`、
   `np.NaN/Inf/Infinity/PINF/NINF/PZERO/NZERO/infty` 等（只补缺失属性）。
2. 恢复函数别名：`product/cumproduct/row_stack/in1d/trapz/alltrue/sometrue/round_/
   msort/mat/asfarray/find_common_type/issubsctype`。
3. 恢复 12 个旧 `numpy.lib.*` 子模块路径（`function_base`、`type_check`、
   `arraysetops`、`polynomial`、`shape_base`、`nanfunctions`、`index_tricks`、
   `twodim_base`、`histograms`、`utils`、`ufunclike`、`emath`）。
4. 包装 `np.array/asarray/asanyarray`：仅当 `copy=False` 且 NumPy 2 抛出
   `ValueError: Unable to avoid copy while creating an array as requested` 时改用
   `copy=None` 重试（与官方迁移 `copy=False` → `asarray` 一致），正常路径透传。
5. 幂等（重复执行返回 `already_applied=True`）、对已存在属性不做覆盖、不打印警告。

## 5. 验证用例与结果

```powershell
# 1) 自检（shim 全部用例 + 5 处源码修补状态 + 新进程 prestartup / __init__）
& 'E:\ComfyUI\.kano\venv\Scripts\python.exe' `
  'E:\ComfyUI\custom_nodes\ComfyUI-Numpy2-Compat\verify.py'

# 2) 查看/应用/回滚 controlnet_aux 修补
& 'E:\ComfyUI\.kano\venv\Scripts\python.exe' `
  'E:\ComfyUI\custom_nodes\ComfyUI-Numpy2-Compat\patch_controlnet_aux.py' --status
& 'E:\ComfyUI\.kano\venv\Scripts\python.exe' `
  'E:\ComfyUI\custom_nodes\ComfyUI-Numpy2-Compat\patch_controlnet_aux.py' --apply
& 'E:\ComfyUI\.kano\venv\Scripts\python.exe' `
  'E:\ComfyUI\custom_nodes\ComfyUI-Numpy2-Compat\patch_controlnet_aux.py' --revert

# 3) 真实 ComfyUI 启动（仅加载本节点，快速退出）
cd E:\ComfyUI
& 'E:\ComfyUI\.kano\venv\Scripts\python.exe' main.py --quick-test-for-ci `
  --disable-all-custom-nodes --whitelist-custom-nodes ComfyUI-Numpy2-Compat --cpu
```

说明：第 3 条已在真实 ComfyUI 启动中跑到预启动完成——日志出现
`[numpy2-compat] v1.0.0 active on numpy 2.3.2...` 与
`Prestartup times for custom nodes: 0.1 seconds: E:\ComfyUI\custom_nodes\ComfyUI-Numpy2-Compat`；
该次快速启动随后在本机启动流程的后续阶段（torch CUDA 警告之后）长时间无新输出，
已被手工终止（退出码 -1），未得到最终退出码 0。节点包加载与 shim 行为已通过下面
`verify.py` 中直接执行 prestartup / `__init__.py` 的新进程用例独立验证。

已验证（2026-12-25，Python 3.13.5 / NumPy 2.3.2）：

| 典型报错 / 场景 | 修复前 | 修复后验证 |
|---|---|---|
| `AttributeError: module 'numpy' has no attribute 'float'`（及 `int/object/str/...`） | 缺失 | `np.float is float`、`np.int is int`、`np.object is object`、`np.str is str` |
| `np.zeros(..., dtype=np.float/int/bool)` | 报错 | 分别生成 `float64`/`int`/`bool_` 数组，旧源码表达式可直接运行 |
| `np.issubdtype(image.dtype, np.float)`（renderer.py） | `AttributeError`；仅映射 `float` 会让 `float32` 返回 `False` | 源码改为 `np.floating`，`np.float32`/`np.float64` 均返回 `True`，编译通过 |
| `ModuleNotFoundError: No module named 'numpy.lib.type_check'` 等旧子模块 | 缺失 | 12 个旧路径均可导入并调用 |
| `np.product/cumproduct/row_stack/in1d/trapz/asfarray/...` | 缺失 | 返回值正确 |
| `np.array([1,2,3], copy=False)` 抛 `Unable to avoid copy...` | `ValueError` | 成功；`np.array(existing, copy=False) is existing`；`copy=True` 仍复制 |
| 旧 `numpy.lib`/属性访问触发 `FutureWarning` | 访问 `np.object`/`np.str` 有警告 | shim 安装后无 `FutureWarning` |
| 新进程执行 `prestartup_script.py` / `__init__.py` | 无 shim | 均输出 `[numpy2-compat] v1.0.0 active on numpy 2.3.2...` 且断言通过 |
| `patch_controlnet_aux.py --status` | 5 处原为 `original` | 应用后全部 `patched`（备份齐全） |

实际验证输出摘要：
```
Python 3.13.5 | NumPy 2.3.2 | E:\ComfyUI\.kano\venv\Scripts\python.exe
Before shim: np.float=False, np.bool=True, numpy.lib.function_base_loaded=False, copy=False(list)=ValueError
[numpy2-compat] v1.0.0 active on numpy 2.3.2: aliases+41, submodules+12, copy_false_compat=on
Shim stats: aliases=41, submodules=12, copy_wrappers=3
Patch state: src/custom_mmpkg/custom_mmcv/ops/nms.py -> patched
Patch state: src/custom_mmpkg/custom_mmcv/ops/pixel_group.py -> patched
Patch state: src/custom_mmpkg/custom_mmcv/cnn/bricks/generalized_attention.py -> patched
Patch state: src/custom_mesh_graphormer/utils/renderer.py -> patched
Patch state: src/custom_controlnet_aux/diffusion_edge/taming/data/coco.py -> patched
Fresh prestartup process: [numpy2-compat] v1.0.0 active on numpy 2.3.2: aliases+41, submodules+12, copy_false_compat=on | FRESH_OK
Fresh node __init__ process: [numpy2-compat] v1.0.0 active on numpy 2.3.2: aliases+41, submodules+12, copy_false_compat=on | NODE_OK
COMFY_NUMPY2_COMPAT_VERIFY_OK
```

## 6. 回滚

按“先补丁、后 shim、再目录”的顺序最稳妥：

1. **回滚 controlnet_aux 源码修补**（恢复原始 5 个文件）：
   ```powershell
   & 'E:\ComfyUI\.kano\venv\Scripts\python.exe' `
     'E:\ComfyUI\custom_nodes\ComfyUI-Numpy2-Compat\patch_controlnet_aux.py' --revert
   & 'E:\ComfyUI\.kano\venv\Scripts\python.exe' `
     'E:\ComfyUI\custom_nodes\ComfyUI-Numpy2-Compat\patch_controlnet_aux.py' --status
   ```
   正常应输出 5 个 `REVERTED`，`--status` 全部为 `ORIGINAL` 且 `backup=no`（备份文件
   被清理）。若文件在修补后被本地改动，脚本默认拒绝覆盖并报 `FAIL`，只有确认可丢弃
   本地改动时才加 `--force`。若备份已被手工删除，脚本会按修复文本反向还原（要求
   当前内容与补丁后文本一致）。
   注：这 5 处修补在 NumPy 1.x/2.x 下都语义正确，若只是禁用 shim 可保留修补；若完全
   回到旧 NumPy 环境，按上面命令还原即可。
2. **禁用 shim**：把 `E:\ComfyUI\custom_nodes\ComfyUI-Numpy2-Compat` 改名为
   `ComfyUI-Numpy2-Compat.disabled`（或删除整个目录；如计划以后删除，先完成第 1 步以恢复
   源码）。删除前确认 `--status` 已是 `ORIGINAL`，则 `backups/` 随目录一起移除不会
   留下未还原修改。
3. 重启 ComfyUI。本节点没有写入 venv、`user/` 配置、ComfyUI 核心或 pip；上述两步即
   恢复原状。环境变量 `NUMPY2_COMPAT_DISABLE` / `NUMPY2_COMPAT_NO_COPY_SHIM` 如设置
   过请一并清除。

## 7. 文件清单

- `prestartup_script.py`：ComfyUI 预启动钩子，保证先于所有自定义节点安装 shim。
- `__init__.py`：幂等重入 + 空节点映射（让节点显示加载成功）。
- `numpy2_compat.py`：运行时 shim 核心（与 Forge Neo 副本一致）。
- `patch_controlnet_aux.py`：5 处源码补丁的 apply/revert/status 工具。
- `backups/comfyui_controlnet_aux/...`：修补前原始文件备份（字节级）。
- `install.py`：空操作安装钩子。
- `verify.py`：自检脚本。
- `README.md`：本文档。
