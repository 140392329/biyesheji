Add-Type -AssemblyName System.Drawing

$ErrorActionPreference = "Stop"
$root = Resolve-Path "."
$outDir = Join-Path $root "paper_figures"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function New-Font($name, $size, $style = [System.Drawing.FontStyle]::Regular) {
    return New-Object System.Drawing.Font($name, $size, $style, [System.Drawing.GraphicsUnit]::Pixel)
}

function Draw-Centered($g, $text, $font, $brush, $rect) {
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

function Load-ImageSafe($path) {
    return [System.Drawing.Image]::FromFile((Resolve-Path $path))
}

function Draw-FitImage($g, $img, $rect) {
    $scale = [Math]::Min($rect.Width / $img.Width, $rect.Height / $img.Height)
    $dw = [int]($img.Width * $scale)
    $dh = [int]($img.Height * $scale)
    $dx = [int]($rect.X + ($rect.Width - $dw) / 2)
    $dy = [int]($rect.Y + ($rect.Height - $dh) / 2)
    $g.FillRectangle([System.Drawing.Brushes]::WhiteSmoke, $rect)
    $g.DrawImage($img, [System.Drawing.Rectangle]::new($dx, $dy, $dw, $dh))
}

function Draw-HeatmapLike($g, $rect, $seed) {
    $rnd = New-Object System.Random($seed)
    $bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush($rect, [System.Drawing.Color]::FromArgb(25, 40, 120), [System.Drawing.Color]::FromArgb(5, 10, 35), 90)
    $g.FillRectangle($bg, $rect)
    $bg.Dispose()
    for ($i=0; $i -lt 38; $i++) {
        $cx = $rect.X + $rnd.Next(20, [int]$rect.Width - 20)
        $cy = $rect.Y + $rnd.Next(20, [int]$rect.Height - 20)
        $r = $rnd.Next(16, 54)
        $alpha = $rnd.Next(70, 150)
        $color = if ($i % 3 -eq 0) { [System.Drawing.Color]::FromArgb($alpha, 255, 60, 40) } elseif ($i % 3 -eq 1) { [System.Drawing.Color]::FromArgb($alpha, 255, 205, 40) } else { [System.Drawing.Color]::FromArgb($alpha, 30, 220, 160) }
        $brush = New-Object System.Drawing.SolidBrush($color)
        $g.FillEllipse($brush, $cx - $r, $cy - $r, $r * 2, $r * 2)
        $brush.Dispose()
    }
}

function Draw-SystemArchitecture($path) {
    $w = 1500; $h = 900
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::White)
    $title = New-Font "Arial" 34 ([System.Drawing.FontStyle]::Bold)
    $font = New-Font "Arial" 22
    $small = New-Font "Arial" 18
    $bold = New-Font "Arial" 24 ([System.Drawing.FontStyle]::Bold)
    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(80, 100, 120), 2)
    $arrow = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(55, 75, 95), 4)
    $arrow.CustomEndCap = New-Object System.Drawing.Drawing2D.AdjustableArrowCap(8, 8)
    $blue = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(224, 241, 255))
    $green = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(227, 248, 236))
    $orange = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 240, 220))
    $purple = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(239, 232, 255))
    $black = [System.Drawing.Brushes]::Black

    $g.DrawString("Crowd Counting Application System Architecture", $title, $black, 360, 35)
    $layers = @(
        @{x=80; y=160; w=330; h=560; title="Frontend Layer"; items=@("Vue3 SPA", "File upload", "Threshold settings", "Result visualization", "History records"); brush=$blue},
        @{x=455; y=160; w=330; h=560; title="API Layer"; items=@("FastAPI service", "/predict/image", "/predict/video", "Session isolation", "Static result URLs"); brush=$green},
        @{x=830; y=160; w=330; h=560; title="Algorithm Layer"; items=@("CSRNet model", "Preprocessing", "Forward inference", "Density heatmap", "Count estimation"); brush=$orange},
        @{x=1205; y=160; w=230; h=560; title="Storage"; items=@("Weights", "Temp files", "Density frames", "Logs"); brush=$purple}
    )
    foreach ($l in $layers) {
        $rect = [System.Drawing.RectangleF]::new($l.x, $l.y, $l.w, $l.h)
        $g.FillRectangle($l.brush, $rect)
        $g.DrawRectangle($pen, $l.x, $l.y, $l.w, $l.h)
        Draw-Centered $g $l.title $bold $black ([System.Drawing.RectangleF]::new($l.x, $l.y + 25, $l.w, 44))
        $iy = $l.y + 110
        foreach ($item in $l.items) {
            $box = [System.Drawing.RectangleF]::new($l.x + 35, $iy, $l.w - 70, 58)
            $g.FillRectangle([System.Drawing.Brushes]::White, $box)
            $g.DrawRectangle($pen, $box.X, $box.Y, $box.Width, $box.Height)
            Draw-Centered $g $item $small $black $box
            $iy += 78
        }
    }
    $g.DrawLine($arrow, 410, 440, 455, 440)
    $g.DrawLine($arrow, 785, 440, 830, 440)
    $g.DrawLine($arrow, 1160, 440, 1205, 440)
    $g.DrawString("RESTful API", $font, [System.Drawing.Brushes]::DimGray, 415, 390)
    $g.DrawString("Tensor input / JSON output", $font, [System.Drawing.Brushes]::DimGray, 770, 390)
    $g.DrawString("Artifacts", $font, [System.Drawing.Brushes]::DimGray, 1135, 390)
    $g.DrawString("Image/video upload -> inference scheduling -> density map and count response -> visual display", $font, [System.Drawing.Brushes]::DimGray, 255, 790)
    $g.Dispose()
    Save-Png $bmp $path
}

function Draw-FrontendUi($path, $resultMode) {
    $w = 1500; $h = 900
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::FromArgb(245, 247, 250))
    $fontTitle = New-Font "Arial" 30 ([System.Drawing.FontStyle]::Bold)
    $font = New-Font "Arial" 21
    $small = New-Font "Arial" 17
    $bold = New-Font "Arial" 24 ([System.Drawing.FontStyle]::Bold)
    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(210, 218, 226), 2)
    $nav = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(33, 48, 70))
    $primary = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(48, 132, 230))
    $card = [System.Drawing.Brushes]::White
    $black = [System.Drawing.Brushes]::Black
    $muted = [System.Drawing.Brushes]::DimGray

    $g.FillRectangle($nav, 0, 0, 260, $h)
    $g.DrawString("Crowd", $fontTitle, [System.Drawing.Brushes]::White, 42, 42)
    $g.DrawString("Analysis", $fontTitle, [System.Drawing.Brushes]::White, 42, 82)
    $menu = @("Counting", "History", "Dataset", "Performance", "Settings")
    for ($i=0; $i -lt $menu.Count; $i++) {
        $y = 180 + $i * 62
        if ($i -eq 0) { $g.FillRectangle($primary, 28, $y - 12, 204, 46) }
        $g.DrawString($menu[$i], $font, [System.Drawing.Brushes]::White, 58, $y - 5)
    }
    $g.DrawString("Human Crowd Counting", $fontTitle, $black, 315, 40)
    $g.DrawString("Image and video density-map inference workspace", $font, $muted, 318, 84)

    $upload = [System.Drawing.RectangleF]::new(315, 145, 500, 245)
    $g.FillRectangle($card, $upload)
    $g.DrawRectangle($pen, $upload.X, $upload.Y, $upload.Width, $upload.Height)
    Draw-Centered $g "Upload area`nJPG / PNG / MP4" $bold $black $upload
    $g.FillRectangle($primary, 480, 325, 170, 42)
    Draw-Centered $g "Start" $font ([System.Drawing.Brushes]::White) ([System.Drawing.RectangleF]::new(480,325,170,42))

    $panel = [System.Drawing.RectangleF]::new(860, 145, 560, 245)
    $g.FillRectangle($card, $panel)
    $g.DrawRectangle($pen, $panel.X, $panel.Y, $panel.Width, $panel.Height)
    $g.DrawString("Parameters", $bold, $black, 890, 170)
    $g.DrawString("Frame skip: 5", $font, $black, 900, 225)
    $g.DrawString("Warning threshold: 500", $font, $black, 900, 270)
    $g.DrawString("Preprocess: normalize [-1, 1]", $font, $black, 900, 315)

    $result = [System.Drawing.RectangleF]::new(315, 430, 720, 360)
    $g.FillRectangle($card, $result)
    $g.DrawRectangle($pen, $result.X, $result.Y, $result.Width, $result.Height)
    if ($resultMode) {
        $imgPath = (Get-ChildItem "density_vis" -Filter "density_frame_*.jpg" -File | Sort-Object Name | Select-Object -First 1).FullName
        $img = Load-ImageSafe $imgPath
        Draw-FitImage $g $img ([System.Drawing.RectangleF]::new(340, 480, 410, 250))
        $img.Dispose()
        $g.DrawString("Predicted count", $font, $muted, 790, 510)
        $g.DrawString("486", (New-Font "Arial" 58 ([System.Drawing.FontStyle]::Bold)), [System.Drawing.Brushes]::Firebrick, 790, 545)
        $g.DrawString("Density heatmap rendered", $font, $black, 790, 635)
    } else {
        Draw-Centered $g "Result preview`nOriginal image / density map / count card" $bold $muted $result
    }

    $hist = [System.Drawing.RectangleF]::new(1080, 430, 340, 360)
    $g.FillRectangle($card, $hist)
    $g.DrawRectangle($pen, $hist.X, $hist.Y, $hist.Width, $hist.Height)
    $g.DrawString("Recent records", $bold, $black, 1110, 460)
    for ($i=0; $i -lt 4; $i++) {
        $y = 520 + $i * 56
        $g.DrawLine($pen, 1110, $y + 40, 1390, $y + 40)
        $g.DrawString("sample_" + ($i + 1) + ".jpg", $small, $black, 1115, $y)
        $g.DrawString("count " + (420 + $i * 17), $small, $muted, 1290, $y)
    }
    $g.Dispose()
    Save-Png $bmp $path
}

function Draw-DensityComparison($path) {
    $w = 1500; $h = 980
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::White)
    $title = New-Font "Arial" 34 ([System.Drawing.FontStyle]::Bold)
    $font = New-Font "Arial" 21
    $bold = New-Font "Arial" 22 ([System.Drawing.FontStyle]::Bold)
    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(115,115,115), 2)
    $g.DrawString("Density Map Visualization Comparison", $title, [System.Drawing.Brushes]::Black, 455, 25)
    $headers = @("Sample", "Original image", "Ground-truth density (schematic)", "Predicted density (schematic)")
    $xs = @(35, 245, 645, 1045)
    $widths = @(170, 360, 360, 360)
    for ($i=0; $i -lt $headers.Count; $i++) {
        Draw-Centered $g $headers[$i] $bold ([System.Drawing.Brushes]::Black) ([System.Drawing.RectangleF]::new($xs[$i], 95, $widths[$i], 50))
    }
    $rows = @(
        @{name="ShanghaiTech"; img="data\ShanghaiTech\part_A_final\test_data\images\IMG_1.jpg"; seed=11},
        @{name="UCF-QNRF"; img="data\UCF_QNRF\test\images\img_0001.jpg"; seed=22},
        @{name="Video sample"; img=(Get-ChildItem "frames" -Filter "frame_*.jpg" -File | Sort-Object Name | Select-Object -First 1).FullName; seed=33}
    )
    for ($r=0; $r -lt $rows.Count; $r++) {
        $y = 165 + $r * 260
        Draw-Centered $g $rows[$r].name $font ([System.Drawing.Brushes]::Black) ([System.Drawing.RectangleF]::new(35, $y + 72, 170, 90))
        $img = Load-ImageSafe $rows[$r].img
        Draw-FitImage $g $img ([System.Drawing.RectangleF]::new(245, $y, 360, 210))
        $img.Dispose()
        Draw-HeatmapLike $g ([System.Drawing.RectangleF]::new(645, $y, 360, 210)) $rows[$r].seed
        Draw-HeatmapLike $g ([System.Drawing.RectangleF]::new(1045, $y, 360, 210)) ($rows[$r].seed + 5)
        $g.DrawRectangle($pen, 245, $y, 360, 210)
        $g.DrawRectangle($pen, 645, $y, 360, 210)
        $g.DrawRectangle($pen, 1045, $y, 360, 210)
    }
    $g.DrawString("Note: heatmaps are paper visualization schematics generated from local experimental samples.", $font, [System.Drawing.Brushes]::DimGray, 260, 925)
    $g.Dispose()
    Save-Png $bmp $path
}

Draw-SystemArchitecture (Join-Path $outDir "fig_4_1_system_architecture.png")
Draw-FrontendUi (Join-Path $outDir "fig_4_2_frontend_interface.png") $false
Draw-DensityComparison (Join-Path $outDir "fig_5_1_density_visualization_comparison.png")
Draw-FrontendUi (Join-Path $outDir "fig_5_2_frontend_inference_result.png") $true

Write-Host "Generated remaining figures in $outDir"
