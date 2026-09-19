"""Read-only machine capabilities. Does not install, allocate GPU tensors or train."""
import json
import platform
import shutil
import sys


def inspect_runtime():
    result={'python':sys.version,'platform':platform.platform(),
            'disk_free_bytes':shutil.disk_usage('.').free,
            'scope':'read_only_runtime_not_benchmark_or_server_authorization'}
    try:
        import torch
        result.update(torch=torch.__version__,compiled_cuda=torch.version.cuda,
                      cuda_available=torch.cuda.is_available(),devices=[])
        if result['cuda_available']:
            for i in range(torch.cuda.device_count()):
                p=torch.cuda.get_device_properties(i)
                result['devices'].append({'index':i,'name':p.name,'total_memory_bytes':p.total_memory,
                                          'compute_capability':[p.major,p.minor]})
    except ImportError:
        result['torch']='not_installed'
    return result


if __name__=='__main__':
    print(json.dumps(inspect_runtime(),ensure_ascii=False,indent=2))
