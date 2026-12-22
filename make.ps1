<#
.SYNOPSIS
    PowerShell mirror of the Makefile, for Windows development.

.DESCRIPTION
    The Makefile stays canonical because CI runs it. This wrapper exposes the
    same target names so a Windows developer can run `.\make.ps1 validate`.
    Keep the two in sync: a target added to one belongs in the other in the
    same commit.

.PARAMETER Target
    The target to run. Omit to list the available targets.

.EXAMPLE
    .\make.ps1 validate
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('help', 'setup', 'fmt', 'lint', 'type', 'test', 'validate', 'run',
                 'migrate', 'load-test', 'docker-build', 'image-size',
                 'fetch-model', 'dummy-model', 'parity-real')]
    [string]$Target = 'help'
)

$ErrorActionPreference = 'Stop'

$RepoRoot = $PSScriptRoot
$DockerImage = if ($env:DOCKER_IMAGE) { $env:DOCKER_IMAGE } else { 'aerocast:dev' }
$LoadTestHost = if ($env:LOAD_TEST_HOST) { $env:LOAD_TEST_HOST } else { 'http://127.0.0.1:8000' }
$LoadTestUsers = if ($env:LOAD_TEST_USERS) { $env:LOAD_TEST_USERS } else { '20' }
$LoadTestRuntime = if ($env:LOAD_TEST_RUNTIME) { $env:LOAD_TEST_RUNTIME } else { '1m' }

# Prefer the project virtualenv; otherwise use the 3.12 launcher explicitly.
# Never a bare `python`, which resolves to 3.14 on this machine.
$VenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'
if (Test-Path $VenvPython) {
    $Python = $VenvPython
    $PythonPrefix = @()
} else {
    $Python = 'py'
    $PythonPrefix = @('-3.12')
}

function Invoke-Step {
    param(
        [Parameter(Mandatory)][string]$Name,
        [Parameter(Mandatory)][string[]]$Arguments,
        [string]$Exe
    )
    if ($Exe) {
        $command = $Exe
        $commandArgs = $Arguments
    } else {
        $command = $Python
        $commandArgs = $PythonPrefix + $Arguments
    }
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $command @commandArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $Name (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

function Assert-Docker {
    docker info --format '{{.ServerVersion}}' 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host ''
        Write-Host 'MISSING DEPENDENCY: Docker.' -ForegroundColor Red
        Write-Host 'Docker Desktop must be running. validate builds the production image,' -ForegroundColor Red
        Write-Host 'and tier 2 tests start a Postgres container via testcontainers.' -ForegroundColor Red
        Write-Host 'Start Docker Desktop and re-run. Tests are never skipped to work around this.' -ForegroundColor Red
        exit 1
    }
}

function Show-ImageSize {
    $sizes = docker history $DockerImage --format '{{.Size}}' --no-trunc
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $totalMb = 0.0
    foreach ($size in $sizes) {
        $text = "$size".Trim()
        if ($text -match '^([0-9.]+)GB$') { $totalMb += [double]$Matches[1] * 1024 }
        elseif ($text -match '^([0-9.]+)MB$') { $totalMb += [double]$Matches[1] }
        elseif ($text -match '^([0-9.]+)kB$') { $totalMb += [double]$Matches[1] / 1024 }
        elseif ($text -match '^([0-9.]+)B$') { $totalMb += [double]$Matches[1] / 1048576 }
    }
    Write-Host ("{0} image size: {1:N1} MB" -f $DockerImage, $totalMb) -ForegroundColor Green
}

function Invoke-Target {
    param([Parameter(Mandatory)][string]$Name)

    switch ($Name) {
        'help' {
            Write-Host 'Targets (mirrors the Makefile):'
            Write-Host '  setup          Install dependencies and pre-commit hooks'
            Write-Host '  fmt            Format with ruff'
            Write-Host '  lint           Lint with ruff (check + format verification)'
            Write-Host '  type           Type-check with mypy --strict'
            Write-Host '  test           Run pytest with coverage'
            Write-Host '  docker-build   Build the production image'
            Write-Host '  image-size     Report the built image size in MB'
            Write-Host '  validate       The done gate: lint + type + test + docker build'
            Write-Host '  run            Run the API locally with reload'
            Write-Host '  migrate        Apply database migrations'
            Write-Host '  fetch-model    Download and verify the pinned model release'
            Write-Host '  dummy-model    Regenerate the committed dummy model fixture'
            Write-Host '  parity-real    Tier 3 parity against the real artifact'
            Write-Host '  load-test      Run Locust headless against LOAD_TEST_HOST'
        }
        'setup' {
            Invoke-Step 'pip upgrade' @('-m', 'pip', 'install', '--upgrade', 'pip')
            Invoke-Step 'install dev requirements' @('-m', 'pip', 'install', '-r', 'requirements-dev.txt')
            Invoke-Step 'install pre-commit hooks' @('-m', 'pre_commit', 'install')
        }
        'fmt' {
            Invoke-Step 'ruff format' @('-m', 'ruff', 'format', '.')
            Invoke-Step 'ruff check --fix' @('-m', 'ruff', 'check', '--fix', '.')
        }
        'lint' {
            Invoke-Step 'ruff check' @('-m', 'ruff', 'check', '.')
            Invoke-Step 'ruff format --check' @('-m', 'ruff', 'format', '--check', '.')
        }
        'type' {
            Invoke-Step 'mypy --strict' @('-m', 'mypy')
        }
        'test' {
            Invoke-Step 'pytest' @('-m', 'pytest', '--cov=src/aerocast',
                                   '--cov-report=term-missing',
                                   '--cov-report=json:coverage.json')
            Invoke-Step 'coverage gates' @('scripts/check_coverage.py')
        }
        'docker-build' {
            Assert-Docker
            Invoke-Step 'docker build' @('build', '--provenance=false', '--sbom=false',
                                         '-t', $DockerImage, '.') -Exe 'docker'
        }
        'image-size' {
            Assert-Docker
            Show-ImageSize
        }
        'fetch-model' {
            Invoke-Step 'fetch model release' @('scripts/fetch_model.py')
        }
        'dummy-model' {
            Invoke-Step 'generate dummy model' @('scripts/generate_dummy_model.py')
        }
        'parity-real' {
            Invoke-Target 'fetch-model'
            $env:AEROCAST_PARITY_BUNDLE = 'models'
            try {
                Invoke-Step 'parity vs real artifact' @('-m', 'pytest', 'tests/parity', '-v')
            } finally {
                Remove-Item Env:\AEROCAST_PARITY_BUNDLE -ErrorAction SilentlyContinue
            }
        }
        'validate' {
            Assert-Docker
            Invoke-Target 'lint'
            Invoke-Target 'type'
            Invoke-Target 'test'
            Invoke-Target 'docker-build'
            Show-ImageSize
            Write-Host 'validate: OK' -ForegroundColor Green
        }
        'run' {
            Invoke-Step 'uvicorn' @('-m', 'uvicorn', 'aerocast.main:create_app', '--factory',
                                    '--app-dir', 'src', '--reload', '--host', '127.0.0.1', '--port', '8000')
        }
        'migrate' {
            Invoke-Step 'alembic upgrade head' @('-m', 'alembic', 'upgrade', 'head')
        }
        'load-test' {
            Invoke-Step 'locust' @('-m', 'locust', '-f', 'loadtest/locustfile.py', '--headless',
                                   '--host', $LoadTestHost, '--users', $LoadTestUsers,
                                   '--spawn-rate', '5', '--run-time', $LoadTestRuntime)
        }
    }
}

Push-Location $RepoRoot
try {
    Invoke-Target $Target
} finally {
    Pop-Location
}
