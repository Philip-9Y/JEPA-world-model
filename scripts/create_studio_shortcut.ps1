$root='D:\deepseek harness workplace\usually\世界模型JEPA-Grasp'
$desk=[Environment]::GetFolderPath('Desktop')
$ws=New-Object -ComObject WScript.Shell
function New-Lnk($name,$module,$desc){
  $lnk=Join-Path $desk $name
  $s=$ws.CreateShortcut($lnk)
  $s.TargetPath=Join-Path $root '.venv\Scripts\pythonw.exe'
  $s.Arguments='-m '+$module
  $s.WorkingDirectory=$root
  $s.IconLocation=(Join-Path $root 'assets\jepa_grasp_icon.ico')+',0'
  $s.Description=$desc
  $s.WindowStyle=1
  $s.Save()
  return $lnk
}
$l1=New-Lnk 'JEPA-Grasp 实时交互软件.lnk' 'experiments.studio.app' 'JEPA-Grasp 实时交互软件：真JEPA在线证据舱 + 随机1物体视觉/规则入篮；训练监督；项目进程'
$l2=New-Lnk 'JEPA-Grasp 模型训练软件.lnk' 'experiments.studio.train_app' 'JEPA-Grasp 模型训练软件：真实PyTorch训练，实时曲线，latest/best'
foreach($l in @($l1,$l2)){ $s=$ws.CreateShortcut($l); Write-Output ("LNK="+$l); Write-Output ("  target="+$s.TargetPath+" args="+$s.Arguments+" icon="+$s.IconLocation+" workdir="+$s.WorkingDirectory) }
