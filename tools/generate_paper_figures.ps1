Add-Type -AssemblyName System.Drawing

$ErrorActionPreference = "Stop"
$root = Resolve-Path "."
$outDir = Join-Path $root "paper_figures"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function New-Font($name, $size, $style = [System.Drawing.FontStyle]::Regular) {
    return New-Object System.Drawing.Font($name, $size, $style, [System.Drawing.GraphicsUnit]::Pixel)
}

function Draw-CenteredText($g, $text, $font, $brush, $rect) {
    $sf = New-Object System.Drawing.StringFormat
    $sf.Alignment = [System.Drawing.StringAlignment]::Center
    $sf.LineAlignment = [System.Drawing.StringAlignment]::Center
    $g.DrawString([string]$text, [System.Drawing.Font]$font, [System.Drawing.Brush]$brush, [System.Drawing.RectangleF]$rect, [System.Drawing.StringFormat]$sf)
    $sf.Dispose()
}

function Save-Png($bmp, $path) {
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}

function Draw-LineChart($path) {
    $epochs = 1..34
    $loss = @(0.0224,0.0172,0.0143,0.0120,0.0107,0.0097,0.0094,0.0088,0.0085,0.0080,0.0083,0.0077,0.0080,0.0078,0.0075,0.0073,0.0074,0.0077,0.0070,0.0074,0.0073,0.0072,0.0075,0.0074,0.0071,0.0069,0.0073,0.0073,0.0070,0.0070,0.0070,0.0070,0.0068,0.0067)
    $mae = @(159.74,134.19,118.86,108.63,101.48,95.82,92.27,89.01,86.83,85.22,84.05,83.07,82.22,81.60,81.07,80.85,80.73,80.60,80.54,80.67,80.77,81.01,81.13,81.44,81.77,82.04,82.30,82.83,83.20,83.54,83.70,83.86,84.06,84.26)

    $w = 1400; $h = 820
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::White)

    $fontTitle = New-Font "Arial" 34 ([System.Drawing.FontStyle]::Bold)
    $font = New-Font "Arial" 20
    $fontSmall = New-Font "Arial" 17
    $black = [System.Drawing.Brushes]::Black
    $grayPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(225,225,225), 1)
    $axisPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(80,80,80), 2)
    $lossPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(43, 120, 228), 4)
    $maePen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(231, 76, 60), 4)

    $g.DrawString("Fine-tuning Training Curves", $fontTitle, $black, 470, 28)
    $plotX = 110; $plotY = 120; $plotW = 1160; $plotH = 560

    for ($i=0; $i -le 5; $i++) {
        $y = $plotY + $plotH * $i / 5
        $g.DrawLine($grayPen, $plotX, $y, $plotX + $plotW, $y)
    }
    for ($i=0; $i -le 6; $i++) {
        $x = $plotX + $plotW * $i / 6
        $g.DrawLine($grayPen, $x, $plotY, $x, $plotY + $plotH)
    }
    $g.DrawRectangle($axisPen, $plotX, $plotY, $plotW, $plotH)

    $lossMin = 0.006; $lossMax = 0.024
    $maeMin = 78; $maeMax = 165
    $ptsLoss = New-Object System.Collections.Generic.List[System.Drawing.PointF]
    $ptsMae = New-Object System.Collections.Generic.List[System.Drawing.PointF]
    for ($i=0; $i -lt $epochs.Count; $i++) {
        $x = $plotX + ($epochs[$i] - 1) * $plotW / 33
        $yLoss = $plotY + ($lossMax - $loss[$i]) * $plotH / ($lossMax - $lossMin)
        $yMae = $plotY + ($maeMax - $mae[$i]) * $plotH / ($maeMax - $maeMin)
        $ptsLoss.Add([System.Drawing.PointF]::new($x, $yLoss))
        $ptsMae.Add([System.Drawing.PointF]::new($x, $yMae))
    }
    $g.DrawLines($lossPen, $ptsLoss.ToArray())
    $g.DrawLines($maePen, $ptsMae.ToArray())

    $bestIndex = 18
    $bestX = $plotX + $bestIndex * $plotW / 33
    $bestY = $plotY + ($maeMax - $mae[$bestIndex]) * $plotH / ($maeMax - $maeMin)
    $bestPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(30, 30, 30), 2)
    $bestPen.DashStyle = [System.Drawing.Drawing2D.DashStyle]::Dash
    $g.DrawLine($bestPen, $bestX, $plotY, $bestX, $plotY + $plotH)
    $g.FillEllipse([System.Drawing.Brushes]::DarkRed, $bestX - 6, $bestY - 6, 12, 12)
    $g.DrawString("Best Val MAE=80.54 (epoch 19)", $fontSmall, [System.Drawing.Brushes]::DarkRed, $bestX + 14, $bestY - 36)

    $g.DrawString("Epoch", $font, $black, $plotX + 530, $plotY + $plotH + 42)
    $g.DrawString("Loss", $font, [System.Drawing.Brushes]::RoyalBlue, 25, $plotY + 245)
    $g.DrawString("Val MAE", $font, [System.Drawing.Brushes]::Firebrick, $plotX + $plotW + 20, $plotY + 245)
    foreach ($tick in @(1,5,10,15,20,25,30,34)) {
        $x = $plotX + ($tick - 1) * $plotW / 33
        Draw-CenteredText $g "$tick" $fontSmall $black ([System.Drawing.RectangleF]::new($x - 20, $plotY + $plotH + 8, 40, 28))
    }
    for ($i=0; $i -le 5; $i++) {
        $lv = $lossMax - ($lossMax - $lossMin) * $i / 5
        $mv = $maeMax - ($maeMax - $maeMin) * $i / 5
        $y = $plotY + $plotH * $i / 5
        $g.DrawString(("{0:N3}" -f $lv), $fontSmall, [System.Drawing.Brushes]::RoyalBlue, 42, $y - 12)
        $g.DrawString(("{0:N0}" -f $mv), $fontSmall, [System.Drawing.Brushes]::Firebrick, $plotX + $plotW + 12, $y - 12)
    }
    $g.DrawLine($lossPen, 455, 735, 535, 735)
    $g.DrawString("Train Loss", $font, $black, 548, 722)
    $g.DrawLine($maePen, 720, 735, 800, 735)
    $g.DrawString("Val MAE", $font, $black, 813, 722)

    $g.Dispose()
    Save-Png $bmp $path
}

function Draw-DatasetFigure($path) {
    $w = 1400; $h = 850
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::White)
    $fontTitle = New-Font "Arial" 34 ([System.Drawing.FontStyle]::Bold)
    $font = New-Font "Arial" 22
    $fontSmall = New-Font "Arial" 18
    $fontBold = New-Font "Arial" 22 ([System.Drawing.FontStyle]::Bold)
    $black = [System.Drawing.Brushes]::Black
    $g.DrawString("UCF-QNRF Split and Annotation Composition", $fontTitle, $black, 330, 30)

    $train = 1201; $test = 334; $total = 1535
    $barX = 130; $barY = 170; $barW = 420; $barH = 430
    $axisPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(70,70,70), 2)
    $g.DrawRectangle($axisPen, $barX, $barY, $barW, $barH)
    $max = 1300
    $trainH = $train * ($barH - 60) / $max
    $testH = $test * ($barH - 60) / $max
    $trainBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(52, 152, 219))
    $testBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(46, 204, 113))
    $g.FillRectangle($trainBrush, $barX + 90, $barY + $barH - 35 - $trainH, 90, $trainH)
    $g.FillRectangle($testBrush, $barX + 250, $barY + $barH - 35 - $testH, 90, $testH)
    $g.DrawString("1201", $fontBold, $black, $barX + 107, $barY + $barH - 72 - $trainH)
    $g.DrawString("334", $fontBold, $black, $barX + 270, $barY + $barH - 72 - $testH)
    $g.DrawString("Train", $font, $black, $barX + 105, $barY + $barH + 14)
    $g.DrawString("Test", $font, $black, $barX + 268, $barY + $barH + 14)
    $g.DrawString("Image files and annotation files are one-to-one matched.", $fontSmall, [System.Drawing.Brushes]::DimGray, $barX + 20, $barY + $barH + 58)

    $pieRect = [System.Drawing.Rectangle]::new(650, 180, 330, 330)
    $g.FillPie($trainBrush, $pieRect, -90, [single](360 * $train / $total))
    $g.FillPie($testBrush, $pieRect, [single](-90 + 360 * $train / $total), [single](360 * $test / $total))
    $g.DrawEllipse($axisPen, $pieRect)
    $g.DrawString("Train 78.2%", $font, $black, 1010, 245)
    $g.FillRectangle($trainBrush, 970, 252, 28, 18)
    $g.DrawString("Test 21.8%", $font, $black, 1010, 295)
    $g.FillRectangle($testBrush, 970, 302, 28, 18)
    $g.DrawString("Total: 1535 images", $fontBold, $black, 725, 540)

    $boxPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(90,90,90), 2)
    $flowY = 660
    $boxes = @(
        @{x=100; t="Raw image`n.jpg"},
        @{x=390; t="Point labels`n.mat"},
        @{x=680; t="Adaptive Gaussian`nK=4"},
        @{x=970; t="Ground-truth density`n.h5"}
    )
    foreach ($b in $boxes) {
        $rect = [System.Drawing.RectangleF]::new($b.x, $flowY, 210, 90)
        $g.FillRectangle([System.Drawing.Brushes]::WhiteSmoke, $rect)
        $g.DrawRectangle($boxPen, $b.x, $flowY, 210, 90)
        Draw-CenteredText $g $b.t $font $black $rect
    }
    $arrowPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(90,90,90), 3)
    $arrowPen.CustomEndCap = New-Object System.Drawing.Drawing2D.AdjustableArrowCap(7, 7)
    $g.DrawLine($arrowPen, 310, $flowY + 45, 385, $flowY + 45)
    $g.DrawLine($arrowPen, 600, $flowY + 45, 675, $flowY + 45)
    $g.DrawLine($arrowPen, 890, $flowY + 45, 965, $flowY + 45)
    $g.DrawString("Each .mat file stores head coordinates; the sum of the generated density map equals the labeled count.", $fontSmall, [System.Drawing.Brushes]::DimGray, 120, 780)

    $g.Dispose()
    Save-Png $bmp $path
}

function Draw-ConfigTable($path) {
    $w = 1400; $h = 760
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::White)
    $fontTitle = New-Font "Arial" 34 ([System.Drawing.FontStyle]::Bold)
    $font = New-Font "Arial" 22
    $fontBold = New-Font "Arial" 22 ([System.Drawing.FontStyle]::Bold)
    $g.DrawString("Fine-tuning Configuration and Result Summary", $fontTitle, [System.Drawing.Brushes]::Black, 360, 35)
    $rows = @(
        @("Dataset", "UCF-QNRF: 1201 training images, 334 test images"),
        @("Pretrained weight", "PartAmodel_best.pth.tar"),
        @("Epoch setting", "50 planned epochs; early stopped at epoch 34"),
        @("Batch / crop", "batch_size=8, crop_size=512, max_size=1024"),
        @("Learning rate", "initial lr=5e-6; decayed to 2.5e-6 at epoch 30"),
        @("Hardware / framework", "RTX 4080 SUPER, PyTorch 2.0.0+cu118, AMP"),
        @("Best validation result", "Val MAE = 80.54 at epoch 19"),
        @("Output checkpoint", "backend/ckpts/finetuned_best.pth.tar")
    )
    $x = 120; $y = 130; $c1 = 310; $c2 = 850; $rh = 62
    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(120,120,120), 2)
    $headBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(225, 239, 251))
    $altBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(248, 250, 252))
    $g.FillRectangle($headBrush, $x, $y, $c1 + $c2, $rh)
    $g.DrawRectangle($pen, $x, $y, $c1 + $c2, $rh)
    $g.DrawLine($pen, $x + $c1, $y, $x + $c1, $y + $rh * ($rows.Count + 1))
    Draw-CenteredText $g "Item" $fontBold ([System.Drawing.Brushes]::Black) ([System.Drawing.RectangleF]::new($x, $y, $c1, $rh))
    Draw-CenteredText $g "Value" $fontBold ([System.Drawing.Brushes]::Black) ([System.Drawing.RectangleF]::new($x + $c1, $y, $c2, $rh))
    for ($i=0; $i -lt $rows.Count; $i++) {
        $ry = $y + $rh * ($i + 1)
        if ($i % 2 -eq 1) { $g.FillRectangle($altBrush, $x, $ry, $c1 + $c2, $rh) }
        $g.DrawRectangle($pen, $x, $ry, $c1 + $c2, $rh)
        Draw-CenteredText $g $rows[$i][0] $font ([System.Drawing.Brushes]::Black) ([System.Drawing.RectangleF]::new($x, $ry, $c1, $rh))
        $g.DrawString($rows[$i][1], $font, [System.Drawing.Brushes]::Black, $x + $c1 + 25, $ry + 17)
    }
    $g.Dispose()
    Save-Png $bmp $path
}

function Draw-VisualComparison($path) {
    $w = 1400; $h = 760
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::White)
    $fontTitle = New-Font "Arial" 34 ([System.Drawing.FontStyle]::Bold)
    $font = New-Font "Arial" 22
    $g.DrawString("Video Frame Density Map Examples", $fontTitle, [System.Drawing.Brushes]::Black, 470, 30)

    $frameFiles = Get-ChildItem "frames" -Filter "frame_*.jpg" -File | Sort-Object Name | Select-Object -First 3
    $densityFiles = Get-ChildItem "density_vis" -Filter "density_frame_*.jpg" -File | Sort-Object Name | Select-Object -First 3
    $cellW = 360; $cellH = 220; $gapX = 60; $startX = 115; $startY = 130
    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(100,100,100), 2)
    for ($i=0; $i -lt 3; $i++) {
        $x = $startX + $i * ($cellW + $gapX)
        $img = [System.Drawing.Image]::FromFile($frameFiles[$i].FullName)
        $g.DrawImage($img, [System.Drawing.Rectangle]::new($x, $startY, $cellW, $cellH))
        $img.Dispose()
        $g.DrawRectangle($pen, $x, $startY, $cellW, $cellH)
        $g.DrawString("Original frame " + ($i + 1), $font, [System.Drawing.Brushes]::Black, $x + 95, $startY + $cellH + 12)

        $den = [System.Drawing.Image]::FromFile($densityFiles[$i].FullName)
        $g.DrawImage($den, [System.Drawing.Rectangle]::new($x, $startY + 320, $cellW, $cellH))
        $den.Dispose()
        $g.DrawRectangle($pen, $x, $startY + 320, $cellW, $cellH)
        $g.DrawString("Predicted density " + ($i + 1), $font, [System.Drawing.Brushes]::Black, $x + 80, $startY + 320 + $cellH + 12)
    }
    $g.DrawString("Top row: sampled video frames. Bottom row: corresponding density heatmaps.", $font, [System.Drawing.Brushes]::DimGray, 290, 705)
    $g.Dispose()
    Save-Png $bmp $path
}

Draw-LineChart (Join-Path $outDir "fig_5_3_training_curves.png")
Draw-DatasetFigure (Join-Path $outDir "fig_5_4_dataset_label_composition.png")
Draw-ConfigTable (Join-Path $outDir "table_5_1_training_summary.png")
Draw-VisualComparison (Join-Path $outDir "fig_5_5_video_density_examples.png")

Write-Host "Generated figures in $outDir"
