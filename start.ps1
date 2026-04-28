param(
    [Alias("Host")]
    [string]$ListenHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$SkipInstall,
    [switch]$NoBrowser,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Write-Step([string]$Message) {
    Write-Host "[start] $Message" -ForegroundColor Cyan
}

function Write-Fail([string]$Message) {
    Write-Host "[error] $Message" -ForegroundColor Red
    exit 1
}

function Test-PythonModule([string]$ModuleName) {
    & python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('$ModuleName') else 1)" *> $null
    return $LASTEXITCODE -eq 0
}

function Load-DotEnv([string]$EnvPath) {
    if (-not (Test-Path $EnvPath)) {
        return
    }

    foreach ($line in Get-Content $EnvPath) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith('#')) {
            continue
        }
        $parts = $trimmed -split '=', 2
        if ($parts.Count -ne 2) {
            continue
        }
        $key = $parts[0].Trim()
        $value = $parts[1].Trim().Trim('"').Trim("'")
        if ($key) {
            Set-Item -Path "Env:$key" -Value $value
        }
    }
    Write-Step "Loaded .env and replaced same-name variables in the current shell"
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Fail "未找到 python，请先安装 Python 3.11 或 3.12。"
}

$npmCommand = Get-Command npm -ErrorAction SilentlyContinue
$frontendBuildEntry = Join-Path $PSScriptRoot 'frontend\dist\index.html'
$npmCacheDir = Join-Path $PSScriptRoot '.npm-cache'
$frontendNeedsInstall = -not (Test-Path (Join-Path $PSScriptRoot 'node_modules\vite')) -or -not (Test-Path (Join-Path $PSScriptRoot 'node_modules\@vitejs\plugin-vue'))

Load-DotEnv (Join-Path $PSScriptRoot '.env')

$requiredModules = @('flask', 'cv2', 'torch', 'timm', 'numpy')
$missingModules = @()

if (-not $SkipInstall) {
    foreach ($module in $requiredModules) {
        if (-not (Test-PythonModule $module)) {
            $missingModules += $module
        }
    }

    if ($missingModules.Count -gt 0) {
        if ($DryRun) {
            Write-Step "Dry run: 将安装缺失依赖：$($missingModules -join ', ')"
        }
        else {
            Write-Step "检测到缺失依赖：$($missingModules -join ', ')"
            Write-Step "开始安装 requirements.txt"
            python -m pip install -i https://pypi.org/simple -r requirements.txt
            if ($LASTEXITCODE -ne 0) {
                Write-Fail "依赖安装失败，请检查网络或 Python 环境。"
            }
        }
    }
    else {
        Write-Step "依赖检查通过"
    }
}
else {
    Write-Step "已跳过依赖安装检查"
}

if (-not $npmCommand) {
    if (-not (Test-Path $frontendBuildEntry)) {
        Write-Fail "未找到 npm，且前端构建产物不存在。请先安装 Node.js 并执行 npm install。"
    }
    Write-Step "未找到 npm，沿用现有前端构建产物"
}
else {
    if (-not $SkipInstall) {
        if ($frontendNeedsInstall) {
            if ($DryRun) {
                Write-Step "Dry run: 将安装前端依赖"
            }
            else {
                Write-Step "开始安装前端依赖"
                npm install --cache "$npmCacheDir"
                if ($LASTEXITCODE -ne 0) {
                    Write-Fail "前端依赖安装失败，请检查 Node.js / npm 环境。"
                }
            }
        }
        else {
            Write-Step "前端依赖检查通过"
        }
    }
    else {
        Write-Step "已跳过前端依赖安装检查"
    }

    if ($DryRun) {
        Write-Step "Dry run: 将执行 npm run typecheck"
        Write-Step "Dry run: 将执行 npm run build"
    }
    else {
        Write-Step "执行前端类型检查"
        npm run typecheck
        if ($LASTEXITCODE -ne 0) {
            Write-Fail "前端类型检查失败。"
        }

        Write-Step "构建前端"
        npm run build
        if ($LASTEXITCODE -ne 0) {
            Write-Fail "前端构建失败。"
        }
    }
}

$env:HOST = "$ListenHost"
$env:PORT = "$Port"
$browserHost = if ($ListenHost -eq '0.0.0.0') { '127.0.0.1' } else { $ListenHost }
$browserUrl = "http://$browserHost`:$Port"

Write-Step "工作目录：$PSScriptRoot"
Write-Step "服务地址：$browserUrl"

if ($DryRun) {
    Write-Step "Dry run: 未真正启动服务"
    exit 0
}

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($Url)
        Start-Sleep -Seconds 3
        Start-Process $Url
    } -ArgumentList $browserUrl | Out-Null
    Write-Step "浏览器将在服务启动后自动打开"
}
else {
    Write-Step "已禁用自动打开浏览器"
}

Write-Step "启动应用服务"
python run_app.py


