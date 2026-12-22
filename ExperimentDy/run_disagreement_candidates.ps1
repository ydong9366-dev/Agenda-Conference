$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $report = Get-Content result/communication/disagreement_audit_v1.json -Raw -Encoding UTF8 | ConvertFrom-Json
    $index = 0
    foreach ($task in $report.tasks) {
        foreach ($edge in $task.candidates) {
            if (@($edge.observations).Count -ne 0) { continue }
            $index++
            $directory = "result/communication/disagreement_v1/$($task.question_id)_$($edge.source)_$($edge.target)"
            $arms = if ($index % 2) { @('retry', 'add') } else { @('add', 'retry') }
            foreach ($arm in $arms) {
                $name = if ($arm -eq 'add') { 'addition' } else { 'retry' }
                python -m ExperimentDy.ablate_cached_communication `
                    --cache $task.cache --question-id $task.question_id `
                    --source-role $edge.source --target-role $edge.target `
                    --operation $arm --output "$directory/${name}_$($task.question_id).json"
                if ($LASTEXITCODE -ne 0) { throw "Replay failed: $directory/$arm" }
            }
            $a = Get-Content "$directory/addition_$($task.question_id).json" -Raw -Encoding UTF8 | ConvertFrom-Json
            $r = Get-Content "$directory/retry_$($task.question_id).json" -Raw -Encoding UTF8 | ConvertFrom-Json
            $delta = [int]$a.result.added_correct - [int]$r.result.added_correct
            Write-Output "[CONTROLLED] $($task.question_id) $($edge.source) -> $($edge.target): $delta"
        }
    }
} finally {
    Pop-Location
}
