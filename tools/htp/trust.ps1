# 自作の NPU プログラムの署名を、この PC に信頼させる / 取り消す。利用者が実行する
#   登録: powershell -ExecutionPolicy Bypass -File tools\htp\trust.ps1        取り消し: 同じ行の最後に -Remove を足す
# 普通の PowerShell から流すと、Windows の確認画面 (UAC) を出して、管理者として同じことをする
# 変えるのは証明書の一覧だけ。起動の設定 (Secure Boot、BitLocker、テスト署名モード) には触らない
param([switch]$Remove)
$ErrorActionPreference = 'Stop'
$cer = Join-Path $PSScriptRoot '..\..\build\htp\key\q4npu.cer'
$print = [Security.Cryptography.X509Certificates.X509Certificate2]::new((Resolve-Path $cer).Path).Thumbprint
$me = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if ($me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    foreach ($s in 'Root', 'TrustedPublisher') {
        $at = "Cert:\LocalMachine\$s"
        if ($Remove) { Get-ChildItem $at | Where-Object Thumbprint -eq $print | Remove-Item }
        else { Import-Certificate -FilePath $cer -CertStoreLocation $at | Out-Null }
    }
}
else {
    $again = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"") + $(if ($Remove) { '-Remove' })
    # Store 版の PowerShell 7 は管理者として開けないことがあるので、Windows に付いている 5.1 を使う
    Start-Process "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -Verb RunAs -Wait -ArgumentList $again
}
foreach ($s in 'Root', 'TrustedPublisher') {
    '{0}: {1}' -f $s, $(if (Test-Path "Cert:\LocalMachine\$s\$print") { 'registered' } else { 'not registered' })
}
