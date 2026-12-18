# exercise argument parsing and batch exit codes against a built CLI executable
param([string]$Executable = 'x64/EIGEN_Release/Watermarking-CLI.exe')
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path $PSScriptRoot -Parent
$executablePath = if ([IO.Path]::IsPathRooted($Executable)) { $Executable } else { Join-Path $taskRoot $Executable }
$cliPath = (Resolve-Path -LiteralPath $executablePath).Path
# keep generated outputs and logs together for inspection
$fixtureDirectory = Join-Path $taskRoot ('x64/review/cli-regression-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $fixtureDirectory | Out-Null
$imagePath = Join-Path $taskRoot 'samples/images/512.png'
$baseArguments = @('--watermark_password', 'regression-password', '--image.path', $imagePath, '--output_path', (Join-Path $fixtureDirectory 'output.png'))
$passed = 0
# close stdin and fail if the command pauses for user input
function Invoke-Case([string]$Name, [string[]]$Arguments, [int]$ExpectedExit, [string]$ExpectedText) {
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = $cliPath
    $start.WorkingDirectory = $fixtureDirectory
    $start.UseShellExecute = $false
    $start.StandardOutputEncoding = [Text.Encoding]::UTF8
    $start.StandardErrorEncoding = [Text.Encoding]::UTF8
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($argument in $Arguments) { $start.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($start)
    $process.StandardInput.Close()
    $stdout = $process.StandardOutput.ReadToEndAsync()
    $stderr = $process.StandardError.ReadToEndAsync()
    if (!$process.WaitForExit(30000)) { $process.Kill(); throw "$Name did not exit without user input" }
    $text = $stdout.Result + $stderr.Result
    Set-Content -LiteralPath (Join-Path $fixtureDirectory "$Name.log") -Value $text
    if ($process.ExitCode -ne $ExpectedExit -or $text -notmatch $ExpectedText -or $text -match 'Press any key') {
        throw "$Name failed: exit $($process.ExitCode), expected $ExpectedExit; output: $text"
    }
    $script:passed++
    Write-Output "PASS $Name"
    $process.Dispose()
}

# an isolated working directory verifies that commands need no external configuration
Invoke-Case 'no-arguments-help' @() 0 'Usage: Watermarking-CLI'
Invoke-Case 'help' @('--help') 0 'Usage: Watermarking-CLI'
Invoke-Case 'valid-defaults' $baseArguments 0 'Embedded watermark.*p = 3, PSNR = 40'
Invoke-Case 'explicit-options' ($baseArguments + @('--p', '5', '--psnr', '42', '--no-pause')) 0 'Embedded watermark.*p = 5, PSNR = 42'
Invoke-Case 'signed-positive-options' ($baseArguments + @('--p= +5', '--psnr=+42')) 0 'Embedded watermark.*p = 5, PSNR = 42'
Invoke-Case 'qualified-and-equals' @('--global.watermark_password=regression-password', '--image.mode=single', "--image.path=$imagePath", "--image.output_path=$fixtureDirectory/output.png", '--global.p=5', '--global.psnr=42') 0 'Embedded watermark.*p = 5, PSNR = 42'
Invoke-Case 'repeated-option' ($baseArguments + @('--p', 'invalid', '--p', '3')) 0 'Embedded watermark'
Invoke-Case 'explicit-gpu-device' ($baseArguments + @('--gpu_device_id', '0')) 0 'Embedded watermark'
# required inputs should produce actionable errors instead of implicit sample operations
Invoke-Case 'missing-password' @('--image.path', $imagePath, '--output_path', "$fixtureDirectory/output.png") 1 'No valid watermark password'
Invoke-Case 'missing-output' @('--watermark_password', 'regression-password', '--image.path', $imagePath) 1 'requires --output_path'
Invoke-Case 'missing-input' @('--watermark_password', 'regression-password', '--output_path', "$fixtureDirectory/output.png") 1 'No valid image file'
Invoke-Case 'unknown-option' @('--not-an-option', 'value') 1 'Unknown command-line option'
Invoke-Case 'missing-value' @('--psnr') 1 'Missing value'
Invoke-Case 'ambiguous-option' @('--mode', 'single') 1 'Ambiguous setting'
Invoke-Case 'positional-argument' @('unexpected') 1 'Unexpected positional argument'
# numeric options must reject trailing text and out-of-range values
foreach ($value in @('3garbage', '999999999999999999999999')) {
    $name = if ($value -eq '3garbage') { 'trailing' } else { 'overflow' }
    Invoke-Case "cli-integer-$name" ($baseArguments + @('--p', $value)) 1 'Invalid integer'
}
foreach ($value in @('40garbage', 'nan', 'inf', '1e50')) {
    $name = if ($value -eq '40garbage') { 'trailing' } else { $value }
    Invoke-Case "cli-number-$name" ($baseArguments + @('--psnr', $value)) 1 'Invalid number'
}
# invalid booleans should fail parsing before a missing video is opened
Invoke-Case 'cli-boolean' @('--watermark_password', 'regression-password', '--video.path', 'missing-video.mkv', '--hw_encoder', 'maybe') 1 'Invalid boolean'
Invoke-Case 'removed-cuda-encoder-option' @('--cuda_hw_encoder', 'true') 1 'Unknown command-line option'
# benchmark defaults must reach sample loading without requiring a password option
Invoke-Case 'benchmark-defaults' @('--bench', '--benchmark_loops', '1') 1 'Benchmark image not found'
Invoke-Case 'benchmark-invalid-loops' @('--bench', '--benchmark_loops', '0') 1 'benchmark_loops must be positive'
$sampleDirectory = Join-Path $fixtureDirectory 'samples/images'
New-Item -ItemType Directory -Path $sampleDirectory | Out-Null
$sample = Join-Path $sampleDirectory '480p.png'
Copy-Item -LiteralPath $imagePath -Destination $sample
Invoke-Case 'benchmark-output-is-input' @('--bench', '--benchmark_output_path', $sample) 1 'must be different files'
if ((Get-FileHash -LiteralPath $sample).Hash -ne (Get-FileHash -LiteralPath $imagePath).Hash) { throw 'Benchmark changed its input image' }
# a corrupt sample makes the benchmark fail after it writes the CSV header
foreach ($name in @('720p.png', '1080p.png', '4k.png')) { Set-Content -LiteralPath (Join-Path $sampleDirectory $name) -Value 'corrupt image' }
Set-Content -LiteralPath (Join-Path $fixtureDirectory 'results.csv') -Value 'previous'
Set-Content -LiteralPath (Join-Path $fixtureDirectory 'results.csv.partial') -Value 'unrelated'
Invoke-Case 'benchmark-failure-keeps-csv' @('--bench', '--benchmark_loops', '1', '--benchmark_output_path', 'results.csv') 1 'Fatal error'
if ((Get-Content -LiteralPath (Join-Path $fixtureDirectory 'results.csv') -Raw).Trim() -ne 'previous') { throw 'A failed benchmark replaced the previous CSV' }
if ((Get-Content -LiteralPath (Join-Path $fixtureDirectory 'results.csv.partial') -Raw).Trim() -ne 'unrelated') { throw 'A failed benchmark changed an unrelated file' }
if (Get-ChildItem -LiteralPath $fixtureDirectory -Filter '.watermark-*') { throw 'A failed benchmark left its temporary CSV' }
# a corrupt image must make a partially successful batch return a failure code
$batchDirectory = Join-Path $fixtureDirectory 'batch'
New-Item -ItemType Directory -Path $batchDirectory | Out-Null
Copy-Item -LiteralPath $imagePath -Destination (Join-Path $batchDirectory 'valid.png')
Set-Content -LiteralPath (Join-Path $batchDirectory 'invalid.png') -Value 'corrupt image'
foreach ($mode in @('batch_detect', 'batch_embed')) {
    Invoke-Case $mode ($baseArguments + @('--image.mode', $mode, '--image.path', $batchDirectory)) 1 'Successfully processed 1/2'
}
# the same batch should succeed once every input is valid
Remove-Item -LiteralPath (Join-Path $batchDirectory 'invalid.png')
Invoke-Case 'complete-batch' ($baseArguments + @('--image.mode', 'batch_detect', '--image.path', $batchDirectory)) 0 'Successfully processed 1/1'
Invoke-Case 'image-batch-device' ($baseArguments + @('--image.mode', 'batch_detect', '--image.path', $batchDirectory, '--image.devices', '0')) 0 'Successfully processed 1/1'
Invoke-Case 'image-batch-duplicate-devices' ($baseArguments + @('--image.mode', 'batch_detect', '--image.path', $batchDirectory, '--image.devices', '0,0')) 1 'selected once'
Invoke-Case 'image-batch-unavailable-device' ($baseArguments + @('--image.mode', 'batch_detect', '--image.path', $batchDirectory, '--image.devices', '99999')) 1 'selected image batch device is unavailable'
Invoke-Case 'image-batch-malformed-devices' ($baseArguments + @('--image.mode', 'batch_detect', '--image.path', $batchDirectory, '--image.devices', '0,')) 1 'device index is missing'
Invoke-Case 'image-devices-single-mode' ($baseArguments + @('--image.devices', '0')) 1 'applies to image batch modes'
Invoke-Case 'video-devices-single-mode' ($baseArguments + @('--video.devices', '0')) 1 'applies to video batch modes'
Invoke-Case 'orphaned-video-mode' ($baseArguments + @('--video.mode', 'detect')) 1 'requires.*--video\.path'
Invoke-Case 'empty-video-path' @('--watermark_password', 'regression-password', '--video.path', '') 1 '--video\.path cannot be empty'
Invoke-Case 'image-and-video' @('--video.path', 'missing.mkv', '--image.path', $imagePath) 1 'cannot be used with'
Invoke-Case 'benchmark-bad-order' @('--bench', '--p', '4') 1 'p must be'
Invoke-Case 'ambiguous-devices-option' @('--devices', '0') 1 'Ambiguous setting'
Invoke-Case 'no-interactive-pause' ($baseArguments + @('--image.mode', 'invalid')) 1 'Invalid mode'
function Write-Pnm([string]$Path, [string]$Header, [int]$PixelBytes, [switch]$Textured) {
    $stream = [IO.File]::Create($Path)
    $bytes = [Text.Encoding]::ASCII.GetBytes($Header)
    $stream.Write($bytes, 0, $bytes.Length)
    $pixels = [byte[]]::new($PixelBytes)
    if ($Textured) { (New-Object Random 7).NextBytes($pixels) }
    $stream.Write($pixels, 0, $PixelBytes)
    $stream.Dispose()
}
$wideImage = Join-Path $fixtureDirectory 'wide.ppm'
Write-Pnm $wideImage "P6`n16400 10`n255`n" (16400 * 10 * 3) -Textured
$existing = Join-Path $fixtureDirectory 'existing.webp'
Set-Content -LiteralPath $existing -Value 'original' -NoNewline
Invoke-Case 'webp-limit-keeps-destination' @('--watermark_password', 'regression-password', '--image.path', $wideImage, '--output_path', $existing) 1 'WebP limit'
if ((Get-Content -LiteralPath $existing -Raw) -ne 'original') { throw 'A failed save changed the existing destination' }
if (Get-ChildItem -LiteralPath $fixtureDirectory -Filter '.watermark-*' -Force) { throw 'A failed save left a temporary file' }
$flatImage = Join-Path $fixtureDirectory 'flat.pgm'
Write-Pnm $flatImage "P5`n64 64`n255`n" (64 * 64)
Invoke-Case 'flat-image-keeps-destination' @('--watermark_password', 'regression-password', '--image.path', $flatImage, '--output_path', $existing) 1 'too little variation in brightness to embed a watermark'
if ((Get-Content -LiteralPath $existing -Raw) -ne 'original') { throw 'A flat image changed the existing destination' }
if (Get-ChildItem -LiteralPath $fixtureDirectory -Filter '.watermark-*' -Force) { throw 'A flat image left a temporary file' }
$flatBatch = Join-Path $fixtureDirectory 'flat-batch'
New-Item -ItemType Directory -Path $flatBatch | Out-Null
Copy-Item -LiteralPath $imagePath -Destination (Join-Path $flatBatch 'valid.png')
Copy-Item -LiteralPath (Join-Path $taskRoot 'samples/images/1080p_flat.png') -Destination (Join-Path $flatBatch 'flat.png')
Invoke-Case 'flat-image-batch' ($baseArguments + @('--image.mode', 'batch_embed', '--image.path', $flatBatch)) 1 'Successfully processed 1/2'
if (Get-ChildItem -LiteralPath (Join-Path $flatBatch 'watermark_output') -Filter 'flat*' -Force) { throw 'A flat batch image was saved' }
$deepImage = Join-Path $fixtureDirectory 'deep.pgm'
Write-Pnm $deepImage "P5`n# 16-bit samples`n4 4`n65535`n" 32
Invoke-Case 'pnm-16-bit' @('--watermark_password', 'regression-password', '--image.path', $deepImage, '--output_path', "$fixtureDirectory/deep.png") 1 '16 bits per sample'
Invoke-Case 'video-batch-format' @('--watermark_password', 'regression-password', '--video.mode', 'batch_embed', '--video.path', 'missing.mkv', '--video.output_format', 'abc.mp4') 1 'mkv or mp4'
$video = Join-Path $taskRoot 'samples/videos/sample_1080p.mkv'
Invoke-Case 'audio-encoder' @('--watermark_password', 'regression-password', '--video.path', $video, '--encode_output_path', "$fixtureDirectory/audio.mkv", '--encode_codec_options', '-c:v aac') 1 'not a video encoder'
Write-Output "$passed CLI regression cases passed. Logs: $fixtureDirectory"
