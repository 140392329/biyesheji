Add-Type -AssemblyName System.IO.Compression.FileSystem

$ErrorActionPreference = "Stop"
$docPath = Resolve-Path "paper_marked_with_figure_positions.docx"
$workDir = Join-Path $env:TEMP ("paper_docx_fix_" + [Guid]::NewGuid().ToString("N"))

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

function Remove-MarkerParagraphs($doc, $patterns) {
    $nodes = @($doc.GetElementsByTagName("w:p"))
    foreach ($node in $nodes) {
        foreach ($pattern in $patterns) {
            if ($node.InnerText -like "*$pattern*") {
                $node.ParentNode.RemoveChild($node) | Out-Null
                break
            }
        }
    }
}

function Insert-AfterText($doc, $ns, $needle, $text, $skip = 0) {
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
    $newP = New-Wp $doc $ns $text
    if ($null -ne $target.NextSibling) {
        $target.ParentNode.InsertBefore($newP, $target.NextSibling) | Out-Null
    } else {
        $target.ParentNode.AppendChild($newP) | Out-Null
    }
    return $true
}

if (Test-Path $workDir) {
    Remove-Item -LiteralPath $workDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $workDir | Out-Null
[System.IO.Compression.ZipFile]::ExtractToDirectory($docPath, $workDir)

$docXmlPath = Join-Path $workDir "word\document.xml"
[xml]$doc = Get-Content -LiteralPath $docXmlPath -Raw -Encoding UTF8
$ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

Remove-MarkerParagraphs $doc @(
    "fig_4_1_system_architecture.png",
    "fig_4_2_frontend_interface.png",
    "fig_5_1_density_visualization_comparison.png",
    "fig_5_2_frontend_inference_result.png"
)

$marked = @()
if (Insert-AfterText $doc $ns "RESTful API" "[FIGURE FILE] Figure 4-1 System architecture diagram. Source file: paper_figures/fig_4_1_system_architecture.png" 0) { $marked += "Figure 4-1" }
if (Insert-AfterText $doc $ns "Vue3 + Composition API" "[FIGURE FILE] Figure 4-2 Frontend interface layout. Source file: paper_figures/fig_4_2_frontend_interface.png" 0) { $marked += "Figure 4-2" }
if (Insert-AfterText $doc $ns "5.3" "[FIGURE FILE] Figure 5-1 Density visualization comparison. Source file: paper_figures/fig_5_1_density_visualization_comparison.png" 1) { $marked += "Figure 5-1" }
if (Insert-AfterText $doc $ns "5.3" "[FIGURE FILE] Figure 5-2 Frontend inference result display. Source file: paper_figures/fig_5_2_frontend_inference_result.png" 1) { $marked += "Figure 5-2" }

$settings = New-Object System.Xml.XmlWriterSettings
$settings.Encoding = New-Object System.Text.UTF8Encoding($false)
$settings.Indent = $false
$writer = [System.Xml.XmlWriter]::Create($docXmlPath, $settings)
$doc.Save($writer)
$writer.Close()

$backup = Join-Path (Resolve-Path ".") "paper_marked_with_figure_positions.before_marker_fix.bak.docx"
Copy-Item -LiteralPath $docPath -Destination $backup -Force
Remove-Item -LiteralPath $docPath -Force
[System.IO.Compression.ZipFile]::CreateFromDirectory($workDir, $docPath)
Remove-Item -LiteralPath $workDir -Recurse -Force

Write-Host ("Fixed: " + $docPath)
Write-Host ("Backup: " + $backup)
Write-Host ("Marked: " + ($marked -join ", "))
