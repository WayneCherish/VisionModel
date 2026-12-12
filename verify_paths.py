import pickle, os
p="/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl"
d=pickle.load(open(p,"rb"))
ok=miss=0
miss_examples=[]
for i in d["infos"][:20]:
    for cam,m in i["cams"].items():
        rel=m["data_path"].replace("./data/nuscenes/","")
        f=os.path.join("/home/wayne/maptr2_work/data/nuscenes",rel)
        if os.path.exists(f): ok+=1
        else:
            miss+=1
            if len(miss_examples)<3: miss_examples.append(f)
print("cam files exist:",ok," missing:",miss)
for e in miss_examples: print("MISS:",e)
