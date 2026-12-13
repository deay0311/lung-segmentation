"""Local, read-only CPU measurement for the frozen Montgomery representatives."""
import argparse
import csv
import ctypes as c
import hashlib
import json
import os
import platform
from pathlib import Path
import statistics as st
import subprocess
import sys
import time
from datetime import datetime
from itertools import permutations
import winreg

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ["OPENCV_OPENCL_RUNTIME"]="disabled"
sys.dont_write_bytecode=True
import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.segmentation import fcn_resnet50

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from models.classical.improved_v3 import improved_v3
from models.unet.unet_model import UNet
from evaluation.io_utils import load_png, read_split
from evaluation.metrics import evaluate_masks

E=ROOT/"results/evaluation"
MODELS=("classical","unet","fcn")
LABELS=("Classical Improved V3","U-Net Baseline","FCN 0.50")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write_json(out,name,data):
    (out/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")

def table(out,name,rows):
    with (out/name).open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def local_system():
    key=r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,key) as k:
        cpu=winreg.QueryValueEx(k,"ProcessorNameString")[0].strip()
    kernel=c.windll.kernel32
    n=c.c_ulong()
    kernel.GetLogicalProcessorInformationEx(0,None,c.byref(n))
    buf=c.create_string_buffer(n.value)
    if not kernel.GetLogicalProcessorInformationEx(0,buf,c.byref(n)):
        raise OSError("Cannot query physical CPU topology")
    physical=0
    pos=0
    while pos<n.value:
        item_size=int.from_bytes(buf.raw[pos+4:pos+8],"little")
        if item_size<8:raise RuntimeError("Invalid Windows topology record")
        physical+=1
        pos+=item_size
    class Memory(c.Structure):
        _fields_=[("length",c.c_ulong),("load",c.c_ulong)]+[(f"v{k}",c.c_ulonglong) for k in range(7)]
    mem=Memory();mem.length=c.sizeof(mem)
    if not kernel.GlobalMemoryStatusEx(c.byref(mem)):
        raise OSError("Cannot query physical memory")
    power=subprocess.check_output(["powercfg","/getactivescheme"]).decode("cp949","replace").strip()
    return dict(cpu=cpu,physical_cores=physical,logical_threads=os.cpu_count(),ram_bytes=mem.v0,os=platform.platform(),power_plan=power)

def stat(vals):
    avg=st.mean(vals)
    return dict(observations=len(vals),mean_ms=avg,median_ms=st.median(vals),population_std_ms=st.pstdev(vals),min_ms=min(vals),max_ms=max(vals),p95_ms=float(np.percentile(vals,95,method="linear")),images_per_second=1000/avg)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="New output directory outside the repository")
    parser.add_argument("--unet-checkpoint", type=Path, required=True)
    parser.add_argument("--fcn-checkpoint", type=Path, required=True)
    parser.add_argument("--fcn-archive-checkpoint", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--fcn-metrics", type=Path, required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    if out.is_relative_to(ROOT.resolve()):parser.error("Output must be outside protected repository")
    out.mkdir(parents=True,exist_ok=False)
    log=[]
    def note(message):
        log.append(message)
        (out/"execution_log.txt").write_text("\n".join(log)+"\n",encoding="utf-8")
        print(message,flush=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    env={**local_system(),"started":datetime.now().astimezone().isoformat(),"python":platform.python_version(),"torch":str(torch.__version__),"torchvision":str(torchvision.__version__),"opencv":cv2.__version__,"numpy":np.__version__,"device":"cpu","torch_threads":torch.get_num_threads(),"torch_interop_threads":torch.get_num_interop_threads(),"opencv_threads":cv2.getNumThreads(),"opencv_opencl":cv2.ocl.useOpenCL(),"parallel_environment":{k:os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","CUDA_VISIBLE_DEVICES","OPENCV_OPENCL_RUNTIME")},"torch_parallel_info":torch.__config__.parallel_info(),"opencv_parallel_framework":next((x.strip() for x in cv2.getBuildInformation().splitlines() if "Parallel framework" in x),None),"script_sha256":digest(Path(__file__))}
    write_json(out,"environment.json",env)
    rounds=10
    orders=list(permutations(MODELS))
    round_order=[list(orders[k%6]) for k in range(rounds)]
    cfg=dict(images=21,batch_size=1,rounds=rounds,warmup_images_per_model=21,round_order=round_order,timer="perf_counter_ns",includes="Preloaded uint8 grayscale to final in-memory uint8 0/255 mask",excludes=["module/model loading","disk I/O","file decode","evaluation","logging"],aggregates="all measured observations, population SD, linear P95, no trimming",case_refs="ordinal positions in official Test split, local-only",threshold=0.5)
    write_json(out,"measurement_config.json",cfg)
    note(f"CPU benchmark started: {env['cpu']}; single compute worker per library")
    names=read_split(ROOT/"data/splits/test.txt",21)
    images=[load_png(ROOT/"data/processed/test/images"/name,(256,256)) for name in names]
    truth=[load_png(ROOT/"data/processed/test/masks"/name,(256,256)) for name in names]
    official=[[load_png(ROOT/"results"/model/"predictions"/name,(256,256)) for name in names] for model in MODELS]
    provenance=read_json(args.provenance)
    up,fp=args.unet_checkpoint,args.fcn_checkpoint
    uh,fh=digest(up),digest(fp)
    assert uh==provenance["download_source_sha256"]["best_unet.pth"]
    # FCN is not in the integration provenance. Compare the two caller-supplied checkpoint files.
    assert fh==digest(args.fcn_archive_checkpoint)
    fmetrics=read_json(args.fcn_metrics)
    assert fmetrics["tag"]=="aug" and not fmetrics["options"]["imagenet_norm"]
    ckp=torch.load(up,map_location="cpu",weights_only=True)
    unet=UNet().eval()
    unet.load_state_dict(ckp["model_state_dict"],strict=True)
    assert ckp["epoch"]==36
    fcn=fcn_resnet50(weights=None,weights_backbone=None,aux_loss=True)
    fcn.classifier[4]=torch.nn.Conv2d(512,1,1)
    fcn.aux_classifier[4]=torch.nn.Conv2d(256,1,1)
    fcn.load_state_dict(torch.load(fp,map_location="cpu",weights_only=True),strict=True)
    fcn.aux_classifier=None
    fcn.eval()
    assert all(next(m.parameters()).device.type=="cpu" for m in (unet,fcn))
    def predict_unet(im):
        x=torch.from_numpy(im).float()/255.0
        return ((torch.sigmoid(unet(x[None,None])[0,0])>=0.5).to(torch.uint8)*255).numpy()
    def predict_fcn(im):
        x=im.astype(np.float32)/255.0
        three=np.stack([x,x,x],axis=0)
        return ((torch.sigmoid(fcn(torch.from_numpy(three)[None])["out"][0,0])>=0.5).to(torch.uint8)*255).numpy()
    infer=dict(zip(MODELS,[improved_v3,predict_unet,predict_fcn]))
    raw=[]; consistency=[]
    with torch.inference_mode():
        warm={m:[infer[m](img) for img in images] for m in MODELS}
        note("Warmup completed: 21 images x 3, excluded")
        for k,order in enumerate(round_order,1):
            for pos,m in enumerate(order,1):
                outputs=[]
                for i,img in enumerate(images):
                    t=time.perf_counter_ns()
                    mask=infer[m](img)
                    elapsed=time.perf_counter_ns()-t
                    outputs.append(mask)
                    raw.append(dict(model=m,round=k,case_ref=f"Test-{i+1:02d}",duration_ns=elapsed,duration_ms=elapsed/1e6,model_order=pos,image_order=i+1,status="ok"))
                assert all(np.array_equal(x,y) for x,y in zip(warm[m],outputs)),f"Unstable output {m} round {k}"
            note(f"Round {k}/{rounds} complete: {' / '.join(order)}")
    report=[]
    for position,m in enumerate(MODELS):
        path=E/m
        off=read_json(path/"summary.json")
        with (path/"per_image_metrics.csv").open(encoding="utf-8-sig",newline="") as file:
            scored={r["filename"]:r for r in csv.DictReader(file)}
        assert off["image_count"]==21 and set(scored)==set(names)
        items=[]
        for i,(name,gold,pred,ref) in enumerate(zip(names,truth,warm[m],official[position]),1):
            assert pred.ndim==2 and pred.shape==(256,256) and pred.dtype==np.uint8 and np.isin(pred,(0,255)).all()
            now=evaluate_masks(gold,pred); old=evaluate_masks(gold,ref)
            assert all(abs(old[x]-float(scored[name][x]))<1e-12 for x in ("dice","iou"))
            items.append(dict(case_ref=f"Test-{i:02d}",pixel_differences=int(np.count_nonzero(pred!=ref)),benchmark_dice=float(now["dice"]),benchmark_iou=float(now["iou"]),official_dice=float(old["dice"]),official_iou=float(old["iou"]),dice_difference=float(now["dice"]-old["dice"]),iou_difference=float(now["iou"]-old["iou"])))
        for key in ("dice","iou"):
            assert abs(st.mean(x["official_"+key] for x in items)-off["mean_"+key])<1e-12
        comp=dict(model=m,images=21,exact_masks=sum(x["pixel_differences"]==0 for x in items),total_pixel_differences=sum(x["pixel_differences"] for x in items),max_pixel_differences=max(x["pixel_differences"] for x in items),mean_dice_difference=st.mean(x["dice_difference"] for x in items),mean_iou_difference=st.mean(x["iou_difference"] for x in items),max_absolute_dice_difference=max(abs(x["dice_difference"]) for x in items),max_absolute_iou_difference=max(abs(x["iou_difference"]) for x in items))
        consistency.append({**comp,"cases":items})
        vals=[x["duration_ms"] for x in raw if x["model"]==m]
        assert len(vals)==210
        report.append(dict(model=m,label=LABELS[position],images=21,rounds=rounds,**stat(vals),test_set_mean_ms=st.mean(vals)*21,official_dice=off["mean_dice"],official_iou=off["mean_iou"],benchmark_dice=st.mean(x["benchmark_dice"] for x in items),benchmark_iou=st.mean(x["benchmark_iou"] for x in items),exact_masks=comp["exact_masks"],pixel_differences=comp["total_pixel_differences"]))
    refs=[f"Test-{i+1:02d}" for i in range(21)]
    rounds_out=[dict(model=m,round=k,**stat([x["duration_ms"] for x in raw if x["model"]==m and x["round"]==k])) for m in MODELS for k in range(1,rounds+1)]
    cases_out=[dict(model=m,case_ref=ref,**stat([x["duration_ms"] for x in raw if x["model"]==m and x["case_ref"]==ref])) for m in MODELS for ref in refs]
    assert len(raw)==630 and all(x["duration_ns"]>0 for x in raw)
    table(out,"raw_measurements.csv",raw)
    table(out,"per_image_summary.csv",cases_out)
    table(out,"per_round_summary.csv",rounds_out)
    table(out,"model_summary.csv",report)
    write_json(out,"model_summary.json",report)
    write_json(out,"output_consistency.json",dict(stable_every_round=True,checkpoint_sha256={"unet":uh,"fcn":fh},checkpoint_evidence={"unet":"official integration provenance + submitted checkpoint epoch 36","fcn":"local official threshold-run checkpoint equals caller-supplied team archive checkpoint; upstream hash unverified"},models=consistency))
    note("630 observations verified. No official artifacts or output masks written.")

if __name__=="__main__":
    main()
