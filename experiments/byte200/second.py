from race import *
more=[
 ('g','.8','fft',3,3,57),
 ('g','.8','fft',4,4,72),
 ('g','.8','fft',4,4,96),
 ('g','.9','fft',4,4,98),
 ('g','.7','fft',5,5,98),
 ('g','.6','fft',4,4,98),
 ('g','1','fft',4,4,99)]
with cf.ThreadPoolExecutor(8) as pool:
    for i,s in enumerate(more):run(s,i+7,pool,steps=22)
