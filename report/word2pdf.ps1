param([string]$in, [string]$out)
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
  $doc = $w.Documents.Open($in, $false, $false)
  $doc.Fields.Update() | Out-Null
  foreach ($t in $doc.TablesOfContents) { $t.Update() }
  $doc.Repaginate()
  foreach ($t in $doc.TablesOfContents) { $t.Update() }
  Write-Output ("pages=" + $doc.ComputeStatistics(2) + " words=" + $doc.ComputeStatistics(0))
  $doc.Save()
  $doc.SaveAs([ref]$out, [ref]17)
  $doc.Close()
} finally { $w.Quit() }
