# 2秒ごとに温度・性能上限・CPUを使っている他プロセスを記録する。終了は呼び出し側が kill する
param([string]$Out)
while ($true) {
  $s = (Get-Counter '\Thermal Zone Information(*)\Temperature','\Processor Information(_Total)\% Performance Limit','\Process(*)\% Processor Time' -ErrorAction SilentlyContinue).CounterSamples
  $t = ($s | Where-Object Path -match 'thermal zone' | Measure-Object CookedValue -Maximum).Maximum - 273
  $l = ($s | Where-Object Path -match 'performance limit').CookedValue
  $o = $s | Where-Object { $_.Path -match '\\process\(' -and $_.InstanceName -notin '_total','idle' -and $_.InstanceName -notmatch '^llama' }
  $sum = ($o | Measure-Object CookedValue -Sum).Sum / 100
  $top = ($o | Sort-Object CookedValue -Descending | Select-Object -First 3 | ForEach-Object { '{0}={1:n1}' -f $_.InstanceName, ($_.CookedValue / 100) }) -join ' '
  '{0}|{1:n0}|{2:n0}|{3:n2}|{4}' -f [DateTimeOffset]::Now.ToUnixTimeMilliseconds(), $t, $l, $sum, $top | Add-Content -Encoding utf8 $Out
  Start-Sleep -Milliseconds 700
}
