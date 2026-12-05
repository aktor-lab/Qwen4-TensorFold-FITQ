import json,sys,glob,os
for f in sorted(glob.glob(sys.argv[1]+'/speed_*.json')):
    d=json.load(open(f))
    print(os.path.basename(f), 'peakVRAM', d.get('peak_vram_mib'))
    for c in d['cells']:
        ks={k:v for k,v in c.items() if not isinstance(v,(list,dict))}
        print('  ',ks)
