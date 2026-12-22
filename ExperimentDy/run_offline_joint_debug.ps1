param(
    [switch]$ClassBalanced,
    [ValidateRange(1, 1000)]
    [int]$Epochs = 30
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $extra = @()
    $saveModel = 'models/vgae/mmlupro/offline_joint_debug.pth'
    if ($ClassBalanced) {
        $extra = @('--class-balanced')
        $saveModel = 'models/vgae/mmlupro/offline_joint_balanced_debug.pth'
    }
    if ($Epochs -ne 30) {
        $saveModel = $saveModel.Replace('.pth', "_${Epochs}epochs.pth")
    }
    python -m ExperimentDy.train_cached_vgae `
        --cache result/communication/mmlupro_contract_v1_5.json result/communication/mmlupro_contract_v1_extra20.json `
        --result-dirs result/communication/contract_v1_controlled5 `
            result/communication/contract_v1_1911_repeat2 `
            result/communication/contract_v1_1911_repeat3 `
            result/communication/contract_v1_extra20_controlled `
            result/communication/disagreement_v1 `
        --debug-fit --epochs $Epochs `
        --save-model $saveModel @extra
    if ($LASTEXITCODE -ne 0) { throw 'Joint debug fit failed' }
} finally {
    Pop-Location
}
