param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('repeat', 'collect', 'compare', 'audit', 'debug-fit')]
    [string]$Step
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $baseline = 'result/communication/mmlupro_contract_v1_5.json'
    $newBaseline = 'result/communication/mmlupro_contract_v1_extra20.json'
    switch ($Step) {
        'repeat' {
            foreach ($run in 2, 3) {
                python -m ExperimentDy.add_cached_communication --cache $baseline `
                    --output-dir "result/communication/contract_v1_1911_repeat$run" `
                    --limit 5 --seed 42 --question-ids 1911 --retry-control
                if ($LASTEXITCODE -ne 0) { throw "Repeat $run failed" }
            }
        }
        'collect' {
            # Seeded sample from the old cache's multi-agent tasks, excluding all five diagnostic IDs.
            # Selection used roles/IDs only, never correctness or observed gains.
            python -m ExperimentDy.collect_mmlupro_communication `
                --selection-model-dir models/agent_selection/score_mlp_3way `
                --per-category 4 --max-agents 3 --llm-name qwen-plus --independent-only `
                --question-ids 9820 10580 3554 719 6004 11445 5523 10748 11506 10899 6431 6607 8659 6945 12228 4908 4267 354 435 10052 `
                --output $newBaseline
            if ($LASTEXITCODE -ne 0) { throw 'Baseline collection failed' }
        }
        'compare' {
            python -m ExperimentDy.add_cached_communication --cache $newBaseline `
                --output-dir result/communication/contract_v1_extra20_controlled `
                --limit 20 --seed 42 --retry-control
            if ($LASTEXITCODE -ne 0) { throw 'Controlled collection failed' }
        }
        'audit' {
            python -m ExperimentDy.train_cached_vgae --cache $newBaseline `
                --result-dirs result/communication/contract_v1_extra20_controlled --audit-only
            if ($LASTEXITCODE -ne 0) { throw 'Audit failed' }
        }
        'debug-fit' {
            python -m ExperimentDy.train_cached_vgae --cache $baseline `
                --result-dirs result/communication/contract_v1_controlled5 `
                result/communication/contract_v1_1911_repeat2 result/communication/contract_v1_1911_repeat3 `
                --debug-fit --epochs 10 --save-model models/vgae/mmlupro/offline_debug_only.pth
            if ($LASTEXITCODE -ne 0) { throw 'Debug fit failed' }
        }
    }
} finally {
    Pop-Location
}
