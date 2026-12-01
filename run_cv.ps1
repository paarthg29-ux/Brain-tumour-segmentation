# 5-fold CV, fold-major: every finished fold is a complete comparison of all models.
# Re-run to continue: finished runs are skipped, interrupted ones resume from last.pth. Stops at the first failure.
# Usage (project root): powershell -ExecutionPolicy Bypass -File run_cv.ps1
$py = 'C:\Users\Admin\miniconda3\envs\ml\python.exe'
$models = 'dual_unet_cacf', 'dual_unet_cross', 'unet', 'unet_wide', 'dual_unet_noattn'
foreach ($k in 0..4) {
    foreach ($m in $models) {
        Write-Host "=== fold $k : $m ($(Get-Date -Format 'yyyy-MM-dd HH:mm')) ==="
        & $py train.py --model $m --fold $k
        if ($LASTEXITCODE -ne 0) { Write-Host "train.py failed for $m fold $k (exit $LASTEXITCODE); re-run to resume"; exit 1 }
    }
    & $py cv_eval.py  # partial results after every finished fold
    if ($LASTEXITCODE -ne 0) { Write-Host "cv_eval.py failed after fold $k"; exit 1 }
}
