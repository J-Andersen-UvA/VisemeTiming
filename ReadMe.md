# Viseme Timing

Estimate how neighboring visemes affect word mouthing in NGT so Mouth Correction can give each viseme a natural duration. Use spoken Dutch for comparison.

Run from this folder in PowerShell. Both batch scripts default to D:\videoDataZNN.

~~~powershell
$py = "$env:USERPROFILE\.pyenv\pyenv-win\versions\3.10.11\python.exe"
& $py .\extract_znn_face.py
& $py .\batch_znn_timing.py
& $py .\mouth_vis.py --pilot-file "D:\videoDataZNN\5328_M20240925_1819\viseme_timing\learned\alignment.json"
~~~

Add --watch to the timing batch in a second terminal to process recordings as extraction finishes.

[Zin in NGT dataset](https://uvaauas.figshare.com/collections/Zin_in_NGT_Dataset/8558478)
