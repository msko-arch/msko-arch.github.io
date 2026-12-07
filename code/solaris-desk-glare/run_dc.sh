# needs Radiance on PATH (rcontrib, oconv); pip install pyradiance supplies the binaries
cd "$(dirname "$0")"
for v in sol cw; do for s in eye desk; do
  rcontrib -I+ -ab 6 -ad 8192 -lw 5e-6 -as 0 -c 4 -n 2 -f reinhartb.cal -e MF=4 -e "gb=rbin+1" -b gb -bn "Nrbins+1" -m skyglow -faf ${v}s.oct < ${s}4.pts > dc_${v}_$s.mtx 2>>dc.log
  echo done $v $s $(date) >> dc.log
done; done
