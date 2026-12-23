import os
import argparse
import shutil
from metrics.utils import get_video_files, find_reference_file, format_duration, format_file_size, print_separator, print_key_value, get_video_info, set_quiet, print_line, get_output_filename, is_quiet, release_models
import tempfile
from tqdm import tqdm

MODES = {
    'ffmpeg': ['ffmpeg-vmaf4k', 'ffmpeg-vmaf', 'ffmpeg-vmaf4k-full', 'ffmpeg-vmaf-full', 'psnr'],
    'vmaf': ['vmaf4k', 'vmaf', 'vmaf4k-full', 'vmaf-full', 'vmaf4k-v1', 'vmaf-v1'],
    'cvqa': ['cvqa-nr', 'cvqa-nr-ms', 'cvqa-fr', 'cvqa-fr-ms'],
    'cvqahdr': ['cvqa-hdr-nr', 'cvqa-hdr-fr'],
    'lpips': ['lpips-alex', 'lpips-vgg'],
    'dover': ['dover'],
    'cover': ['cover'],
    'cvvdp': ['cvvdp-fhd', 'cvvdp-4k'],
    'uvq': ['uvq', 'uvq1p5'],
    'maxvqa': ['maxvqa'],
    'mdtvsfa': ['mdtvsfa'],
    'pyiqa': ['musiq', 'brisque', 'niqe', 'clipiqa', 'clipiqa+', 'dists', 'fsim', 'nlpd', 'ahiq', 'pieapp', 'maniqa'],
    'piq': ['haarpsi'],
    'pieapp': [],
    'jpegxl': ['ssimulacra2', 'butteraugli'],
    'fastvqa': ['fastvqa', 'fastervqa'],
    'qalign': ['qalign'],
    'finevq': ['finevq'],
    'campvqa': ['campvqa', 'campvqa-finevd'],
    'check': ['check']
}

FR_MODES = ['check', 'vmaf4k', 'vmaf', 'vmaf4k-full', 'vmaf-full', 'vmaf4k-v1', 'vmaf-v1', 'psnr', 'cvqa-fr', 'cvqa-fr-ms', 'cvqa-hdr-fr', 'lpips-alex', 'lpips-vgg', 'dists', 'ssimulacra2', 'butteraugli', 'cvvdp-fhd', 'cvvdp-4k', 'fsim', 'nlpd', 'pieapp', 'haarpsi']
NR_MODES = ['cvqa-nr', 'cvqa-nr-ms', 'cvqa-hdr-nr', 'dover', 'cover', 'uvq', 'maxvqa', 'musiq', 'qalign', 'fastvqa', 'fastervqa', 'brisque', 'niqe', 'clipiqa', 'clipiqa+', 'maniqa', 'mdtvsfa', 'finevq', 'campvqa', 'campvqa-finevd']
AVAILABLE_MODES = [mode for sublist in MODES.values() for mode in sublist]
AVAILABLE_MODES.sort()


def check_model_availability(mode, rebuild=False):
    if mode in MODES['vmaf']:
        from metrics.vmaf import check_vmaf
        if not check_vmaf(rebuild=rebuild):
            return False

    if mode in MODES['dover']:
        from metrics.dover import check_dover
        if not check_dover(rebuild=rebuild):
            return False

    if mode in MODES['cover']:
        from metrics.cover import check_cover
        if not check_cover(rebuild=rebuild):
            return False

    if mode in MODES['cvqa']:
        from metrics.cvqa.cvqa import check_cvqa
        if not check_cvqa():
            return False

    if mode in MODES['cvqahdr']:
        from metrics.cvqahdr import check_cvqahdr
        if not check_cvqahdr(rebuild=rebuild):
            return False

    if mode in MODES['cvvdp']:
        from metrics.colorvideovdp import check_cvvdp
        if not check_cvvdp(rebuild=rebuild):
            return False

    if mode in MODES['uvq']:
        from metrics.uvq import check_uvq
        if not check_uvq(rebuild=rebuild):
            return False

    if mode in MODES['maxvqa']:
        from metrics.maxvqa import check_maxvqa
        if not check_maxvqa(rebuild=rebuild):
            return False
        
    if mode in MODES['mdtvsfa']:
        from metrics.mdtvsfa import check_mdtvsfa
        if not check_mdtvsfa(rebuild=rebuild):
            return False

    if mode in MODES['pyiqa']:
        from metrics.pyiqa import check_pyiqa
        if not check_pyiqa(mode):
            return False

    if mode in MODES['piq']:
        from metrics.piq import check_piq
        if not check_piq(mode):
            return False

    if mode in MODES['jpegxl']:
        from metrics.jpegxl import check_jpegxl
        if not check_jpegxl(mode):
            return False
    
    if mode in MODES['fastvqa']:
        from metrics.fastvqa import check_fastvqa
        if not check_fastvqa(rebuild=rebuild):
            return False

    if mode in MODES['qalign']:
        from metrics.qalign import check_qalign
        if not check_qalign(rebuild=rebuild):
            return False

    if mode in MODES['finevq']:
        from metrics.finevq import check_finevq
        if not check_finevq(rebuild=rebuild):
            return False

    if mode in MODES['campvqa']:
        from metrics.campvqa import check_campvqa
        if not check_campvqa(rebuild=rebuild):
            return False

    return True


def compare_video_properties(reference, distorted, ignore_framecount=False):
    ref_info = get_video_info(reference)
    dist_info = get_video_info(distorted)
    
    if not ref_info or not dist_info:
        print_key_value("ERROR", "Could not retrieve video information", force=True)
        return False
    
    print_line()
    print_line(f"{'ATTRIBUTE':<13} {'REFERENCE':<14} {'DISTORTED':<14}")
    print_line(f"{'Resolution':<13} {ref_info['resolution']:<14} {dist_info['resolution']:<14}")
    print_line(f"{'Framerate':<13} {ref_info['fps']:.3f} fps{'':<4} {dist_info['fps']:.3f} fps{'':<4}")
    print_line(f"{'Frame count':<13} {ref_info['frame_count']:<14} {dist_info['frame_count']:<14}")
    print_line(f"{'Duration':<13} {format_duration(ref_info['duration']):<14} {format_duration(dist_info['duration']):<14}")
    print_line(f"{'Pixel format':<13} {ref_info['pix_fmt']:<14} {dist_info['pix_fmt']:<14}")
    print_line(f"{'Color range':<13} {ref_info['color_range']:<14} {dist_info['color_range']:<14}")
    print_line(f"{'File size':<13} {format_file_size(ref_info['file_size']):<14} {format_file_size(dist_info['file_size']):<14}")
    print_line(f"{'Timebase':<13} {ref_info['timebase']:<14} {dist_info['timebase']:<14}")
        
    messages = [] 
    if ref_info['width'] != dist_info['width'] or ref_info['height'] != dist_info['height']:
        messages.append(("ERROR", "Resolution mismatch"))
    
    if ref_info['frame_count'] != dist_info['frame_count']:
        messages.append(("WARNING" if ignore_framecount else "ERROR", "Frame count mismatch"))

    fps_tolerance = 0.001
    if abs(ref_info['fps'] - dist_info['fps']) > fps_tolerance:
        messages.append(("WARNING", "Framerate mismatch"))

    if ref_info['color_range'] != dist_info['color_range'] and ref_info['color_range'] != 'unknown' and dist_info['color_range'] != 'unknown':
        messages.append(("WARNING", "Color range mismatch"))
    
    if ref_info['pix_fmt'] != dist_info['pix_fmt']:
        messages.append(("WARNING", "Pixel format mismatch"))
    
    if ref_info['timebase'] != dist_info['timebase']:
        messages.append(("ERROR", "Timebase mismatch"))
    
    has_errors = any(level == "ERROR" for level, _ in messages)
    has_warnings = any(level == "WARNING" for level, _ in messages)
    if len(messages) > 0:
        print_line()

    for level, msg in messages:
        print_key_value(level, msg)
        
    if has_errors:
        return False
    
    if has_warnings:
        print_line("This may affect results but analysis will continue...")
        
    return True


def run_analysis(mode, distorted, reference=None, output_dir=None, temp_dir=None, ignore_framecount=False):
    
    if output_dir is not None:
        output_file = get_output_filename(distorted, mode, output_dir)
        if os.path.exists(output_file):
            print_line(f"{output_file} exists already - SKIPPING!", force=True)
            return True, None

    properties_match = True
    scale = None
    reference_fps = None # for vmaf
    if mode in FR_MODES and reference is not None:
        properties_match = compare_video_properties(reference, distorted, ignore_framecount)

        if mode == 'check':
            return properties_match, None
        
        elif not properties_match and ('vmaf' or 'psnr' in mode):
            ref_info = get_video_info(reference)
            dis_info = get_video_info(distorted)

            if ref_info is None or dis_info is None:
                return properties_match, None

            if ref_info['width'] != dis_info['width'] or ref_info['height'] != dis_info['height']:
                scale = (ref_info['width'], ref_info['height'])
                print_line(f"Scaling distorted video to {scale[0]}x{scale[1]} for analysis", force=True)
            
            if ref_info['timebase'] != dis_info['timebase']:
                reference_fps = ref_info['fps']
                print_line(f"Forcing (ref) FPS to avoid timebase issue", force=True)

        elif not properties_match:
            return properties_match, None

    if mode in MODES['ffmpeg']:
        from metrics.ffmpeg import run_ffmpeg
        return properties_match, run_ffmpeg(mode, distorted, reference, scale, reference_fps, output_dir)
    elif mode in MODES['vmaf']:
        from metrics.vmaf import run_vmaf
        return properties_match, run_vmaf(mode, distorted, reference, scale, reference_fps, output_dir, temp_dir=temp_dir)
    elif mode in MODES['cvqa']:
        from metrics.cvqa.cvqa import run_cvqa
        return properties_match, run_cvqa(mode, distorted, reference, output_dir)
    elif mode in MODES['cvqahdr']:
        from metrics.cvqahdr import run_cvqahdr
        return properties_match, run_cvqahdr(mode, distorted, reference, output_dir)
    elif mode in MODES['lpips']:
        from metrics.lpips import run_lpips
        return properties_match, run_lpips(mode, distorted, reference, output_dir, scale=scale, ignore_framecount=ignore_framecount)
    elif mode in MODES['dover']:
        from metrics.dover import run_dover
        return properties_match, run_dover(mode, distorted, output_dir)
    elif mode in MODES['cover']:
        from metrics.cover import run_cover
        return properties_match, run_cover(mode, distorted, output_dir)
    elif mode in MODES['cvvdp']:
        from metrics.colorvideovdp import run_cvvdp
        display = 'standard_fhd' if 'fhd' in mode else 'standard_4k'
        return properties_match, run_cvvdp(mode, distorted, reference, output_dir, display=display)
    elif mode in MODES['uvq']:
        from metrics.uvq import run_uvq
        return properties_match, run_uvq(mode, distorted, output_dir)
    elif mode in MODES['maxvqa']:
        from metrics.maxvqa import run_maxvqa
        return properties_match, run_maxvqa(mode, distorted, reference, output_dir)
    elif mode in MODES['mdtvsfa']:
        from metrics.mdtvsfa import run_mdtvsfa
        return properties_match, run_mdtvsfa(mode, distorted, output_dir)
    elif mode in MODES['pyiqa']:
        from metrics.pyiqa import run_pyiqa
        return properties_match, run_pyiqa(mode, distorted, reference, output_dir, scale=scale)
    elif mode in MODES['piq']:
        from metrics.piq import run_piq
        return properties_match, run_piq(mode, distorted, reference, output_dir, scale=scale)
    elif mode in MODES['pieapp']:
        from metrics.pieapp import run_pieapp
        return properties_match, run_pieapp(mode, distorted, reference, output_dir)
    elif mode in MODES['jpegxl']:
        from metrics.jpegxl import run_jpegxl_metric
        return properties_match, run_jpegxl_metric(mode, distorted, reference, output_dir, scale=scale, ignore_framecount=ignore_framecount)
    elif mode in MODES['fastvqa']:
        from metrics.fastvqa import run_fastvqa
        return properties_match, run_fastvqa(mode, distorted, output_dir)
    elif mode in MODES['qalign']:
        from metrics.qalign import run_qalign
        return properties_match, run_qalign(mode, distorted, output_dir)
    elif mode in MODES['finevq']:
        from metrics.finevq import run_finevq
        return properties_match, run_finevq(mode, distorted, output_dir)
    elif mode in MODES['campvqa']:
        from metrics.campvqa import run_campvqa
        return properties_match, run_campvqa(mode, distorted, output_dir)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def split_and_order(files, num_splits=1, split_id=0, process_order=0):
    files = sorted(files)
    n = len(files)
    start = (n * split_id) // num_splits
    end = (n * (split_id + 1)) // num_splits
    files = files[start:end]

    if process_order == 1:
        files = files[::-1]
    elif process_order in (2, 3): # center-out
        mid = len(files) // 2
        files = files[mid:] + files[:mid]
        if process_order == 3:
            files = files[::-1]
    return files


def get_jobs(distorted_files, reference_files, mode, output_dir):
    jobs = []
    for distorted in distorted_files:

        if os.path.exists(get_output_filename(distorted, mode, output_dir)):
            continue

        reference = None
        if not reference_files:
            reference = None
        elif len(reference_files) == 1:
            reference = reference_files[0]
        elif len(reference_files) > 1:
            reference = find_reference_file(distorted, reference_files)

        if not reference and mode in FR_MODES:
            print_line(f"ERROR: No reference file found for {distorted}", force=True)
            continue
        
        jobs.append((mode, distorted, reference, output_dir))
    
    return jobs


def vqcheck(args, mode, temp_dir):

    print_separator("STARTING VQCHECK")

    if os.path.isfile(args.distorted):
        distorted_files = [args.distorted, ]
    else:
        distorted_files = get_video_files(args.distorted)

    total_available = len(distorted_files)
    distorted_files = split_and_order(distorted_files, args.num_splits, args.split_id, args.process_order)
    
    reference_files = []
    if args.reference:
        if os.path.isfile(args.reference):
            reference_files = [args.reference,]
        else:
            reference_files = get_video_files(args.reference)

    print_key_value("Distorted", f"{args.distorted} ({len(distorted_files)})")
    if args.num_splits > 1:
        print_key_value("Split", f"{args.split_id + 1}/{args.num_splits} ({len(distorted_files)} of {total_available} files)")
    if args.process_order != 0:
        print_key_value("Order", ['normal', 'reverse', 'center-out', 'center-out reversed'][args.process_order])
    if args.reference:
        print_key_value("Reference", f"{args.reference} ({len(reference_files)})")

    if mode in FR_MODES and not args.reference:
        print_line("ERROR: Reference video is required for the selected mode", force=True)
        return

    output_dir = None
    if args.output is not None:
        output_dir = args.output
        if output_dir.lower() != mode.lower():
            output_dir = os.path.join(args.output, mode)

    # just print
    if args.output:
        print_key_value("Output", f"{output_dir}")

    total_files = len(distorted_files)
    matching_properties = 0
    perfect_match = 0
    jobs = get_jobs(distorted_files, reference_files, mode, output_dir)
    print_key_value("Jobs", str(len(jobs)))

    if is_quiet():
        print_line(f"VQCheck | Mode: {mode} | Jobs: {len(jobs)} | Output {output_dir}", force=True)

    print_key_value("Mode", f"{mode}")
    if not check_model_availability(mode, args.rebuild):
        return

    jobs_progress = tqdm(jobs, unit='video', desc=mode.upper(), bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} {rate_inv_fmt} [{elapsed}<{remaining}]")

    for (mode, distorted, reference, output_dir) in jobs_progress:

        print_separator(f"VQCheck ({mode})", newline=True)
        print_key_value("Distorted", distorted)
        if reference:
            print_key_value("Reference", reference)
        properties_match, results = run_analysis(mode, distorted, reference, output_dir, temp_dir=temp_dir, ignore_framecount=args.ignore_framecount)
        if not properties_match and results is None:
            print_line("SKIPPED (property mismatch)", force=True)
        print_separator()

        if properties_match:
            matching_properties += 1
            
        if results:
            if 'psnr' in mode:
                if results.get('psnr_avg', 0) == float('inf'):
                    perfect_match += 1
            elif 'lpips' in mode:
                if results.get('metadata', {}).get('mean_distance', 1) == 0:
                    perfect_match += 1
            else:
                if results.get('psnr', 0) >= 60: # == inf for VMAF tool
                    perfect_match += 1

    release_models()  # free this mode's model workers before the next mode

    if total_files > 1:
        print_separator("SUMMARY", newline=True)
        print_key_value("Files Processed", str(total_files))
        if mode in FR_MODES:
            print_key_value("Matching Properties", str(matching_properties))
            print_key_value("Perfect Matches", str(perfect_match))
        print_separator()
    
def main():
    parser = argparse.ArgumentParser(description='Run video quality analysis comparing a distorted video against a reference video')
    parser.add_argument("-d", '--distorted', required=True, help='Distorted (compressed) video file or folder')
    parser.add_argument("-r", '--reference', help='Reference (original) video file or folder (required for FR methods)')
    parser.add_argument("-m", '--mode', nargs='+', choices=AVAILABLE_MODES, default='vmaf4k-full')
    parser.add_argument('-o', '--output', nargs='?', const='.', help='Save output files. Optional: specify directory')
    parser.add_argument('-q', '--quiet', default=False, action='store_true', help='Enable quiet output')
    parser.add_argument('--rebuild', default=False, action='store_true', help='Delete and rebuild the selected model if applicable')
    parser.add_argument('--ignore-framecount', default=False, action='store_true', help='Treat frame count mismatch as warning (compares the overlapping frames)')
    parser.add_argument('--tempdir', help='Specify temporary directory to use')
    parser.add_argument('--process-order', type=int, default=0, choices=[0, 1, 2, 3], help='File order within this split (per mode): 0=normal, 1=reverse, 2=center-out (middle->end, then start->middle), 3=reverse of 2')
    parser.add_argument('--num-splits', type=int, default=1, help='Split the sorted file list into N contiguous blocks')
    parser.add_argument('--split-id', type=int, default=0, help='Split to process')
    args = parser.parse_args()

    if args.num_splits < 1 or not (0 <= args.split_id < args.num_splits):
        print_line("ERROR: --split-id must be between 0 and --num-splits - 1", force=True)
        return

    set_quiet(args.quiet)

    if args.tempdir:
        os.makedirs(args.tempdir, exist_ok=True)
        temp_dir = tempfile.mkdtemp(prefix='vqcheck_temp_', dir=args.tempdir)
    else:
        temp_dir = tempfile.mkdtemp(prefix='vqcheck_temp_')

    modes = args.mode if isinstance(args.mode, list) else [args.mode]
    modes = [mode.strip() for mode in modes]
    modes = [mode for mode in modes if mode in AVAILABLE_MODES]
    if len(modes) == 0:
        print_line("ERROR: No valid modes selected", force=True)
        return
    if len(modes) > 1:
        print_separator()
        print_line(f"BATCH MODES: {', '.join(modes)}", force=True)
        print_separator()
        print()

    try:
        for mode in modes:
            vqcheck(args, mode=mode, temp_dir=temp_dir)
            print()
    except KeyboardInterrupt:
        print_line("VQCheck stopped by user", force=True)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
