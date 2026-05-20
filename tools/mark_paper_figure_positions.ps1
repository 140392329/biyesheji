Add-Type -AssemblyName System.IO.Compression.FileSystem

$ErrorActionPreference = "Stop"
$sourceDoc = Get-ChildItem -File -Filter "*2022084116.docx" | Where-Object { $_.Name -notlike "*marked*" } | Select-Object -First 1
if ($null -eq $sourceDoc) {
    throw "Source docx not found."
}
$targetDoc = Join-Path (Resolve-Path ".") "paper_marked_with_figure_positions.docx"
$workDir = Join-Path $env:TEMP ("paper_docx_" + [Guid]::NewGuid().ToString("N"))

function New-Wp($doc, $ns, $text) {
    $p = $doc.CreateElement("w", "p", $ns)
    $r = $doc.CreateElement("w", "r", $ns)
    $t = $doc.CreateElement("w", "t", $ns)
    $space = $doc.CreateAttribute("xml", "space", "http://www.w3.org/XML/1998/namespace")
    $space.Value = "preserve"
    $t.Attributes.Append($space) | Out-Null
    $t.InnerText = $text
    $r.AppendChild($t) | Out-Null
    $p.AppendChild($r) | Out-Null
    return $p
}

function Insert-AfterText($doc, $ns, $needle, $texts, $skip = 0) {
    $nodes = $doc.GetElementsByTagName("w:p")
    $target = $null
    $seen = 0
    foreach ($node in $nodes) {
        if ($node.InnerText -like "*$needle*") {
            if ($seen -ge $skip) {
                $target = $node
                break
            }
            $seen += 1
        }
    }
    if ($null -eq $target) {
        return $false
    }
    $parent = $target.ParentNode
    $next = $target.NextSibling
    foreach ($text in $texts) {
        $newP = New-Wp $doc $ns $text
        if ($null -ne $next) {
            $parent.InsertBefore($newP, $next) | Out-Null
        } else {
            $parent.AppendChild($newP) | Out-Null
        }
    }
    return $true
}

if (Test-Path $targetDoc) {
    Remove-Item -LiteralPath $targetDoc -Force
}
if (Test-Path $workDir) {
    Remove-Item -LiteralPath $workDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $workDir | Out-Null

[System.IO.Compression.ZipFile]::ExtractToDirectory($sourceDoc.FullName, $workDir)
$docXmlPath = Join-Path $workDir "word\document.xml"
[xml]$doc = Get-Content -LiteralPath $docXmlPath -Raw -Encoding UTF8
$ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

$inserted = @()

$ok = Insert-AfterText $doc $ns "5.1.1" @(
    "[TABLE POSITION] Table 5-1 Fine-tuning configuration and result summary. Source file: paper_figures/table_5_1_training_summary.png"
) 1
if ($ok) { $inserted += "Table 5-1" }

$ok = Insert-AfterText $doc $ns "5.1.2" @(
    "[FIGURE POSITION] Figure 5-1 UCF-QNRF dataset split and annotation composition. Source file: paper_figures/fig_5_4_dataset_label_composition.png"
) 1
if ($ok) { $inserted += "Figure 5-1" }

$ok = Insert-AfterText $doc $ns "4.5.2" @(
    "[FIGURE POSITION] Figure 4-3 Fine-tuning loss and validation MAE curves. Source file: paper_figures/fig_5_3_training_curves.png"
) 1
if ($ok) { $inserted += "Figure 4-3" }

$ok = Insert-AfterText $doc $ns "5.3" @(
    "[FIGURE POSITION] Figure 5-2 Generated video-frame density visualization examples. Source file: paper_figures/fig_5_5_video_density_examples.png"
) 1
if ($ok) { $inserted += "Figure 5-2" }

$settings = New-Object System.Xml.XmlWriterSettings
$settings.Encoding = New-Object System.Text.UTF8Encoding($false)
$settings.Indent = $false
$writer = [System.Xml.XmlWriter]::Create($docXmlPath, $settings)
$doc.Save($writer)
$writer.Close()

[System.IO.Compression.ZipFile]::CreateFromDirectory($workDir, $targetDoc)
Remove-Item -LiteralPath $workDir -Recurse -Force

Write-Host ("Created: " + $targetDoc)
Write-Host ("Inserted markers: " + ($inserted -join ", "))
