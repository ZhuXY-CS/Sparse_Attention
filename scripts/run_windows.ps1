# Windows 原生环境的完整实验（RTX 5070 Ti Laptop 与 RTX 4060 Laptop 通用）。
# 在 sparse_attention_lab 目录执行：  powershell -ExecutionPolicy Bypass -File scripts\run_windows.ps1 -Tag 5070ti
# 可选：-FreeToken D:\src\FreeToken   （克隆 FlashML-org/FreeToken 后传入路径，启用 MSA Triton kernel）
#       -NSASource D:\src\native-sparse-attention-triton
#                                     （克隆 XunhaoLai 仓库后传入路径，启用 NSA Triton kernel；
#                                      已 pip 安装时可不传。能否导入以实际 import 为准，失败则跳过）
#       -MaxLength 16384              （4060 显存或内存不足时调小）
#       -TorchMaxLength 8192          （PyTorch 参考实现的计时上限，4060 上可调小以省显存）
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [string]$FreeToken = "",
    [string]$NSASource = "",
    [int]$MaxLength = 32768,
    [int]$TorchMaxLength = 16384
)
$ErrorActionPreference = "Stop"

# Windows PowerShell 5.1 在 Stop 模式下重定向原生命令的 stderr 会直接中止脚本，
# 所以探测 import 时临时切到 Continue，只看退出码。
function Test-PyImport([string]$Statement) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        python -c $Statement 2>&1 | Out-Null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $old
    }
}

# 原生命令失败不会触发 $ErrorActionPreference，每步之后手动检查退出码。
function Assert-Step([string]$Name) {
    if ($LASTEXITCODE -ne 0) { throw "$Name 失败，退出码 $LASTEXITCODE" }
}

python -c "import torch, triton; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability(), 'triton', triton.__version__)"
Assert-Step "环境检查"
python -m unittest -v test_operators test_backends
Assert-Step "单元测试"

$causalLengths = @(4096, 8192, 16384, 32768) | Where-Object { $_ -le $MaxLength }
$squareLengths = @(1024, 4096, 16384) | Where-Object { $_ -le $MaxLength }   # ACC-ViT 需要平方长度
$causalImpls = @("torch", "flex")
$skipped = @()

if ($FreeToken -ne "") {
    $env:PYTHONPATH = "$FreeToken\python;$env:PYTHONPATH"
}
if (Test-PyImport "from freetoken.kernel.triton.minimax_m3_sparse import m3_index_score_prefill") {
    $causalImpls += "msa-freetoken"
} else {
    $skipped += "msa-freetoken（导入失败：用 -FreeToken 指向克隆的 FreeToken 仓库）"
}

if ($NSASource -ne "") {
    $env:PYTHONPATH = "$NSASource;$env:PYTHONPATH"
}
# 与 native_backends.make_triton_nsa 的导入完全相同。上游包的 __init__ 可能连带导入 flash_attn，
# 所以直接试导入，而不是分别检查目录和 flash_attn。滑窗分支没有 flash_attn 时自动用 Flex。
if (Test-PyImport "from native_sparse_attention.ops import compressed_attention, linear_compress, topk_sparse_attention") {
    $causalImpls += "nsa-triton"
} else {
    $skipped += "nsa-triton（导入失败：用 -NSASource 指向上游仓库，并确认其依赖已装好；否则改用 scripts/run_wsl.sh）"
}

Write-Host "causal 组的实现：$($causalImpls -join ' ')" -ForegroundColor Cyan
if ($skipped.Count -gt 0) {
    Write-Host "本次跳过的硬件后端：" -ForegroundColor Yellow
    $skipped | ForEach-Object { Write-Host "  - $_" -ForegroundColor Yellow }
}

# 1. 同一因果约束下的五种方法（BigBird / ACC-ViT 为 causal adapter）。
python benchmark.py --device cuda --torch-max-length $TorchMaxLength --suite comparison --impls torch flex --lengths $squareLengths --out "results/${Tag}_comparison.csv"
Assert-Step "comparison 组"
# 2. 语言因果组拉长到 32K：Sparse Transformer、NSA、MSA 的选块在这里才开始真正稀疏。
python benchmark.py --device cuda --torch-max-length $TorchMaxLength --suite causal --impls $causalImpls --lengths $causalLengths --out "results/${Tag}_causal.csv"
Assert-Step "causal 组"
# 3. 二维双向组：BigBird、ACC-ViT（Flex 与窗口重排 SDPA 两种 kernel）。
python benchmark.py --device cuda --torch-max-length $TorchMaxLength --suite vision --impls torch flex --lengths $squareLengths --out "results/${Tag}_vision.csv"
Assert-Step "vision 组"

python plot_results.py "results/${Tag}_comparison.csv" "results/${Tag}_causal.csv" "results/${Tag}_vision.csv" --out "figures/$Tag"
Assert-Step "绘图"

if ($causalImpls -notcontains "nsa-triton") {
    Write-Host "提醒：本次没有 NSA 的硬件结果，NSA 只出现在 PyTorch 参考行。请在 WSL 里执行 scripts/run_wsl.sh $Tag 补齐。" -ForegroundColor Yellow
}
