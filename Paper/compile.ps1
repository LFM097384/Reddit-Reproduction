# LaTeX文档编译脚本
# 用于快速编译main.tex文档，包括处理参考文献

param(
    [switch]$Clean,
    [switch]$Force,
    [string]$Document = "ChatGPT_Polarization_Paper"
)

# 设置工作目录
$WorkingDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $WorkingDir

Write-Host "===== LaTeX 编译脚本 =====" -ForegroundColor Green
Write-Host "工作目录: $WorkingDir" -ForegroundColor Cyan
Write-Host "文档名称: $Document" -ForegroundColor Cyan

# 清理函数
function Clean-AuxFiles {
    param([string]$DocName)
    
    Write-Host "清理辅助文件..." -ForegroundColor Yellow
    $AuxFiles = @("$DocName.aux", "$DocName.bbl", "$DocName.blg", "$DocName.log", 
                  "$DocName.fls", "$DocName.fdb_latexmk", "$DocName.out", 
                  "$DocName.toc", "$DocName.lof", "$DocName.lot",
                  "$DocName.bcf", "$DocName.run.xml")  # biblatex/biber 文件
    
    foreach ($file in $AuxFiles) {
        if (Test-Path $file) {
            Remove-Item $file -ErrorAction SilentlyContinue
            Write-Host "删除: $file" -ForegroundColor DarkGray
        }
    }
}

# 错误检查函数
function Check-CompileError {
    param([int]$ExitCode, [string]$Step)
    
    if ($ExitCode -ne 0) {
        Write-Host "错误: $Step 失败 (退出码: $ExitCode)" -ForegroundColor Red
        if (-not $Force) {
            Write-Host "使用 -Force 参数可以忽略错误继续执行" -ForegroundColor Yellow
            exit $ExitCode
        } else {
            Write-Host "忽略错误，继续执行..." -ForegroundColor Yellow
        }
    } else {
        Write-Host "$Step 成功完成" -ForegroundColor Green
    }
}

# 检查必要文件
if (-not (Test-Path "$Document.tex")) {
    Write-Host "错误: 找不到 $Document.tex 文件" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "References.bib")) {
    Write-Host "警告: 找不到 References.bib 文件" -ForegroundColor Yellow
}

# 如果指定了Clean参数，只清理文件并退出
if ($Clean) {
    Clean-AuxFiles $Document
    Write-Host "清理完成" -ForegroundColor Green
    exit 0
}

try {
    # 步骤1: 清理旧的辅助文件
    Write-Host "`n步骤 1/5: 清理旧的辅助文件" -ForegroundColor Cyan
    Clean-AuxFiles $Document

    # 步骤2: 第一次pdflatex编译
    Write-Host "`n步骤 2/5: 第一次 pdflatex 编译" -ForegroundColor Cyan
    Write-Host "执行: pdflatex -interaction=nonstopmode $Document.tex" -ForegroundColor DarkGray
    $process = Start-Process -FilePath "pdflatex" -ArgumentList "-interaction=nonstopmode", "$Document.tex" -Wait -PassThru -NoNewWindow
    Check-CompileError $process.ExitCode "第一次 pdflatex 编译"

    # 步骤3: Biber处理参考文献（biblatex后端）
    Write-Host "`n步骤 3/5: Biber 处理参考文献" -ForegroundColor Cyan
    if (Test-Path "References.bib") {
        Write-Host "执行: biber $Document" -ForegroundColor DarkGray
        $process = Start-Process -FilePath "biber" -ArgumentList "$Document" -Wait -PassThru -NoNewWindow
        Check-CompileError $process.ExitCode "Biber 编译"
    } else {
        Write-Host "跳过 Biber (未找到 References.bib)" -ForegroundColor Yellow
    }

    # 步骤4: 第二次pdflatex编译
    Write-Host "`n步骤 4/5: 第二次 pdflatex 编译" -ForegroundColor Cyan
    Write-Host "执行: pdflatex -interaction=nonstopmode $Document.tex" -ForegroundColor DarkGray
    $process = Start-Process -FilePath "pdflatex" -ArgumentList "-interaction=nonstopmode", "$Document.tex" -Wait -PassThru -NoNewWindow
    Check-CompileError $process.ExitCode "第二次 pdflatex 编译"

    # 步骤5: 第三次pdflatex编译（确保引用正确）
    Write-Host "`n步骤 5/5: 第三次 pdflatex 编译" -ForegroundColor Cyan
    Write-Host "执行: pdflatex -interaction=nonstopmode $Document.tex" -ForegroundColor DarkGray
    $process = Start-Process -FilePath "pdflatex" -ArgumentList "-interaction=nonstopmode", "$Document.tex" -Wait -PassThru -NoNewWindow
    Check-CompileError $process.ExitCode "第三次 pdflatex 编译"

    # 检查输出文件
    if (Test-Path "$Document.pdf") {
        $pdfInfo = Get-Item "$Document.pdf"
        Write-Host "`n编译完成！" -ForegroundColor Green
        Write-Host "输出文件: $($pdfInfo.FullName)" -ForegroundColor Cyan
        Write-Host "文件大小: $([math]::Round($pdfInfo.Length / 1MB, 2)) MB" -ForegroundColor Cyan
        Write-Host "修改时间: $($pdfInfo.LastWriteTime)" -ForegroundColor Cyan
        
        # 询问是否打开PDF
        $response = Read-Host "`n是否打开PDF文件? (y/N)"
        if ($response -eq "y" -or $response -eq "Y") {
            Start-Process "$Document.pdf"
        }
    } else {
        Write-Host "`n编译可能失败：未找到输出PDF文件" -ForegroundColor Red
        exit 1
    }

} catch {
    Write-Host "`n编译过程中发生错误: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

Write-Host "`n===== 编译脚本完成 =====" -ForegroundColor Green
