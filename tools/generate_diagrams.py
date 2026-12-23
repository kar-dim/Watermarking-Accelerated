#!/usr/bin/env python3
"""Draw the README diagrams as self-contained SVGs.

Install:  python -m pip install -r tools/requirements.txt
Generate: python tools/generate_diagrams.py
Check:    python tools/generate_diagrams.py --check

Update this source when a pipeline changes, then regenerate the SVG files.
The published files use the CMU Serif font, without it the
text falls back to the Computer Modern font of matplotlib. --check needs the
same font and matplotlib version as the last run.
"""

import argparse
import io
import sys
from pathlib import Path

try:
    from figure_style import (CPU, EITHER, GPU, LABEL_SIZE, MARGIN, MUTED, NAME_SIZE, TITLE_SIZE, WIDTH, arrow, box, cell, finish_canvas, key,
                              new_canvas, outline, route, rule, save_svg, write)
except ImportError as error:
    sys.exit(f"error: the diagrams need matplotlib: python -m pip install -r tools/requirements.txt ({error})")


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "thesis_data" / "diagrams"
RIGHT = WIDTH - MARGIN
ON_GPU, ON_CPU = GPU[1], CPU[1]
# space between an arrow and the boxes it connects
CLEAR = 1.5
GAP = 14.0

GUTTER = 64.0
LANE_GAP = 6.0
LANE_WIDTH = (RIGHT - GUTTER - 2 * LANE_GAP) / 3
LANE_HEADER = 28.0
ROW_HEIGHT = 26.0
FALLBACK = "fallback"


def lane_center(index):
    return GUTTER + index * (LANE_WIDTH + LANE_GAP) + LANE_WIDTH / 2


def down(axes, x, top, bottom, *kinds):
    """Arrow between two rows, orange when one of its ends is CPU work."""
    arrow(axes, (x, top - CLEAR), (x, bottom + CLEAR), ON_CPU if CPU in kinds else ON_GPU)


def wide_box(axes, top, name, text):
    """Full width CPU box, returns its bottom."""
    height = 30.0
    outline(axes, MARGIN, top - height, RIGHT - MARGIN, height, CPU)
    write(axes, WIDTH / 2, top - 10, name, NAME_SIZE, bold=True)
    write(axes, WIDTH / 2, top - 21.5, text)
    return top - height


def lane_arrows(axes, top):
    """One arrow per lane, returns the top of the next part."""
    for index in range(3):
        down(axes, lane_center(index), top, top - GAP, CPU)
    return top - GAP


def draw_lanes(axes, top, lanes, row_names, detection_end=None):
    """Three lanes with the same rows, returns the bottom of the lanes.

    A lane is (title, subtitle, kind, rows). A row is one box or two boxes side by side as (name, note, kind),
    FALLBACK after them adds a dashed arrow from the first box to the second one.
    detection_end is the last row that detection runs.
    """
    rule_space = 6.0 if detection_end is not None else 0.0
    row_tops = []
    for index in range(len(row_names)):
        after_rule = detection_end is not None and index > detection_end
        row_tops.append(top - LANE_HEADER - index * (ROW_HEIGHT + GAP) - (rule_space if after_rule else 0))
    bottom = row_tops[-1] - ROW_HEIGHT - 6
    for lane_index, (title, subtitle, lane_kind, rows) in enumerate(lanes):
        center = lane_center(lane_index)
        left = center - LANE_WIDTH / 2
        outline(axes, left, bottom, LANE_WIDTH, top - bottom, ("white", lane_kind[1]), dashed=True)
        write(axes, center, top - 10, title, NAME_SIZE, bold=True)
        write(axes, center, top - 20.5, subtitle, color=lane_kind[1])
        above = []
        for row, row_top in zip(rows, row_tops):
            boxes = [item for item in row if item != FALLBACK]
            between = 15.0 if FALLBACK in row else 6.0
            width = (LANE_WIDTH - 10 - between * (len(boxes) - 1)) / len(boxes)
            here = []
            for index, (name, note, kind) in enumerate(boxes):
                box_left = left + 5 + index * (width + between)
                box(axes, box_left, row_top - ROW_HEIGHT, width, ROW_HEIGHT, name, note, kind, size=LABEL_SIZE if len(boxes) > 1 else NAME_SIZE)
                here.append((box_left + width / 2, kind))
            if FALLBACK in row:
                start, middle = left + 5 + width, row_top - ROW_HEIGHT / 2
                arrow(axes, (start + CLEAR, middle), (start + between - CLEAR, middle), ON_CPU, dashed=True)
            # two boxes on either side need two arrows
            columns = above if len(above) > len(here) else here
            for x, kind in columns if above else []:
                down(axes, x, row_top + GAP + (rule_space if row_top == row_tops[-1] else 0), row_top, kind, above[0][1] if len(above) == 1 else kind,
                     here[0][1] if len(here) == 1 else kind)
            above = here
    for name, row_top in zip(row_names, row_tops):
        write(axes, GUTTER - 6, row_top - ROW_HEIGHT / 2, name, color=MUTED, align="right")
    if detection_end is not None:
        y = (row_tops[detection_end] - ROW_HEIGHT + row_tops[detection_end + 1]) / 2
        rule(axes, y, MARGIN, RIGHT)
        write(axes, MARGIN, y + 5.5, "detection", color=ON_CPU, align="left")
        write(axes, MARGIN, y - 5.5, "ends here", color=ON_CPU, align="left")
    return bottom


def image_pipeline():
    """Image watermarking in the three builds. CUDA uses nvJPEG for JPEG files, CPU libraries handle the other formats."""
    figure, axes = new_canvas()
    width, height = 176.0, 28.0
    for center, name, note in ((WIDTH * 0.27, "Single image", "Qt embeds or detects, the CLI embeds"),
                               (WIDTH * 0.73, "Image batch", "The selected GPUs share one file queue")):
        box(axes, center - width / 2, -height, width, height, name, note, CPU)
        down(axes, center, -height, -height - GAP, CPU)
    y = wide_box(axes, -height - GAP, "Watermark session", "Password for the watermark, prediction window p, strength as a PSNR target")
    y = lane_arrows(axes, y)
    jpeg = [("nvJPEG", "JPEG files", GPU), ("CPU libraries", "other formats", CPU)]
    libraries = [("CPU libraries", "all formats", CPU)]
    y = draw_lanes(axes, y, [
        ("CUDA build", "NVIDIA GPU", GPU,
         [jpeg, [("Rotate, extract luma", "CUDA kernels", GPU)], [("Embed or detect", "CUDA kernels", GPU)], jpeg]),
        ("OpenCL build", "NVIDIA, AMD or Intel GPU", GPU,
         [libraries, [("Rotate, extract luma", "OpenCL kernels", GPU)], [("Embed or detect", "OpenCL kernels", GPU)], libraries]),
        ("Eigen build", "CPU", CPU,
         [libraries, [("Rotate, extract luma", "Eigen and OpenMP", CPU)], [("Embed or detect", "Eigen and OpenMP", CPU)], libraries]),
    ], ("Decoding", "Preparation", "Watermark", "Saving"), detection_end=2)
    key(axes, y - 11, [("On the GPU", GPU), ("On the CPU", CPU)], left=GUTTER)
    return finish_canvas(figure, axes, y - 16)


def video_pipeline():
    """Video watermarking in the three builds, from the FFmpeg input to the joined output file."""
    figure, axes = new_canvas()
    y = wide_box(axes, 0, "Input video", "FFmpeg reads the video stream and keeps the audio and subtitles for the output")
    y = lane_arrows(axes, y)
    software = ("CPU decoder", "then upload", CPU)
    encoder = ("CPU encoder", "default", CPU)
    y = draw_lanes(axes, y, [
        ("CUDA build", "NVIDIA GPU", GPU, [
            [("NVDEC", "GPU decoder", GPU), software, FALLBACK], [("Convert to 8-bit SDR", "CUDA, HDR tone mapping", GPU)],
            [("Watermark the luma plane", "CUDA kernels", GPU)], [encoder, ("NVENC", "optional", GPU)]]),
        ("OpenCL build", "NVIDIA, AMD or Intel GPU", GPU, [
            [("D3D11VA", "or Intel QSV", GPU), software, FALLBACK], [("Convert to 8-bit SDR", "OpenCL, HDR tone mapping", GPU)],
            [("Watermark the luma plane", "OpenCL kernels", GPU)], [encoder, ("NVENC, QSV,", "AMF, optional", GPU)]]),
        ("Eigen build", "CPU", CPU, [
            [("CPU decoder", "FFmpeg", CPU)], [("Convert to 8-bit SDR", "FFmpeg, HDR tone mapping", CPU)],
            [("Watermark the luma plane", "Eigen and OpenMP", CPU)], [("CPU encoder", "FFmpeg", CPU)]]),
    ], ("Decoding", "Conversion", "Watermark", "Encoding"), detection_end=2)
    y = lane_arrows(axes, y)
    y = wide_box(axes, y, "Output video", "FFmpeg joins the encoded video with the audio and subtitles") - 11
    x = key(axes, y, [("On the GPU", GPU), ("On the CPU", CPU)], left=GUTTER)
    arrow(axes, (x, y), (x + 14, y), ON_CPU, dashed=True)
    write(axes, x + 18, y, "Fallback when the setup or the first frame fails", color=MUTED, align="left")
    return finish_canvas(figure, axes, y - 5)


def draw_steps(axes, left, width, tops, height, steps):
    """Boxes from top to bottom with an arrow between them."""
    for index, (name, note, kind) in enumerate(steps):
        box(axes, left, tops[index] - height, width, height, name, note, kind)
        if index:
            down(axes, left + width / 2, tops[index - 1] - height, tops[index], kind, steps[index - 1][2])


def video_architecture():
    """The processing thread and the encode thread of one video worker, and how their work on different frames overlaps."""
    figure, axes = new_canvas()
    height = 27.0
    step = height + GAP
    left_width, right_width, box_width = 180.0, 198.0, 164.0
    left, right = MARGIN + 8, RIGHT - right_width + 8
    # the dashed line needs a taller gap before the last step
    left_tops = [-LANE_HEADER - index * step - (6 if index == 3 else 0) for index in range(4)]
    right_tops = [-LANE_HEADER - index * (step + 2) for index in range(4)]
    bottom = left_tops[3] - height - 7
    for lane_left, width, title, note in ((MARGIN, left_width, "Processing thread", "decodes and watermarks"),
                                          (RIGHT - right_width, right_width, "Encode thread", "runs only for embedding")):
        outline(axes, lane_left, bottom, width, -bottom, ("white", MUTED), dashed=True)
        write(axes, lane_left + 9, -10, title, NAME_SIZE, bold=True, align="left")
        write(axes, lane_left + 9, -20.5, note, color=MUTED, align="left")
    draw_steps(axes, left, box_width, left_tops, height, [
        ("Decode pump", "Read packets, feed FFmpeg, drain frames", CPU), ("Prepare the frame", "Convert to 8-bit SDR, start the copies", EITHER),
        ("Watermark the selected frames", "CUDA or OpenCL kernels, or Eigen", EITHER), ("Hand off an owned frame", "GPU surface or CPU buffer", CPU)])
    draw_steps(axes, right, box_width, right_tops, height, [
        ("Take the next item", "Video frame or audio, subtitle packet", CPU), ("Wait for the frame copy", "Only if it is still pending", CPU),
        ("Encode the frame", "CPU or GPU encoder", EITHER), ("Write the packets", "Video, audio and subtitles", CPU)])
    split = (left_tops[2] - height + left_tops[3]) / 2
    rule(axes, split, MARGIN + 4, MARGIN + left_width - 4)
    write(axes, MARGIN + left_width - 5, split + 5.3, "detection ends here", color=ON_CPU, align="right")

    # one cell for each item the queue can hold
    center, cell_width, cell_height, cell_step, count = (MARGIN + left_width + RIGHT - right_width) / 2, 42.0, 6.6, 8.0, 8
    first, last = left_tops[0] - height / 2, left_tops[3] - height / 2
    queue_top = (first + last + count * cell_step) / 2
    queue_bottom = queue_top - count * cell_step + (cell_step - cell_height)
    for index in range(count):
        cell(axes, center - cell_width / 2, queue_top - index * cell_step - cell_height, cell_width, cell_height, CPU)
    write(axes, center, -10, "Encode queue", NAME_SIZE, bold=True)
    write(axes, center, -20.5, "eight items at most", color=MUTED)
    start = left + box_width + CLEAR
    route(axes, [(start, first), (center, first), (center, queue_top + CLEAR)], ON_CPU)
    route(axes, [(start, last), (center, last), (center, queue_bottom - CLEAR)], ON_CPU)
    write(axes, center - 4, first - 6.5, "packets", color=ON_CPU, align="right")
    write(axes, center - 4, last + 6.5, "frames", color=ON_CPU, align="right")
    turn, middle = center + cell_width / 2 + 13, (queue_top + queue_bottom) / 2
    route(axes, [(center + cell_width / 2 + CLEAR, middle), (turn, middle), (turn, first), (right - CLEAR, first)], ON_CPU)
    # audio and subtitle packets are written without encoding
    side = right + box_width
    write_middle = right_tops[3] - height / 2
    route(axes, [(side + CLEAR, first), (side + 11, first), (side + 11, write_middle), (side + CLEAR, write_middle)], ON_CPU)
    write(axes, side + 18, (first + write_middle) / 2, "packets", color=ON_CPU, rotation=90)

    down(axes, left + box_width / 2, bottom, bottom - GAP, CPU)
    down(axes, right + box_width / 2, bottom, bottom - GAP, CPU)
    y = wide_box(axes, bottom - GAP, "Finish the file", "The processing thread joins the encode thread, flushes the encoder and writes the trailer") - 11
    key(axes, y, [("On the CPU", CPU), ("On the GPU or the CPU", EITHER)])

    y -= 26
    write(axes, MARGIN + 1, y, "GPU work on different frames can overlap", TITLE_SIZE, bold=True, align="left")
    write(axes, RIGHT - 34, y, "Time", color=MUTED, align="right")
    arrow(axes, (RIGHT - 30, y), (RIGHT, y), MUTED)
    y -= 13
    slots, frames, lane = 6, 4, 14.0
    slot = (RIGHT - GUTTER) / slots
    for row, name in enumerate(("Decoding", "Watermark", "Encoding")):
        row_bottom = y - (row + 1) * lane - row * 5
        write(axes, GUTTER - 6, row_bottom + lane / 2, name, color=MUTED, align="right")
        for frame in range(frames):
            box(axes, GUTTER + (row + frame) * slot + 1, row_bottom, slot - 2, lane, f"frame {frame + 1}")
    return finish_canvas(figure, axes, y - 3 * lane - 10)


def batch_architecture():
    """Whole files from one shared queue, one full pipeline per selected GPU, and the backup attempt for the final video."""
    figure, axes = new_canvas()
    y = wide_box(axes, 0, "Shared file queue", "Images or videos, each free GPU takes the next whole file")
    y = lane_arrows(axes, y)
    rows = [[("Read the file", "Load image or decode video", EITHER)], [("Embed or detect", "CUDA or OpenCL kernels", GPU)],
            [("Finish the result", "Save image or encode video", EITHER)]]
    y = draw_lanes(axes, y, [(name, "own session and buffers", GPU, rows) for name in ("GPU 1", "GPU 2", "GPU N")], ("Input", "Watermark", "Output"))
    y = lane_arrows(axes, y)
    y = wide_box(axes, y, "Published results", "Saved images, saved videos or detection results") - 11
    key(axes, y, [("On the GPU", GPU), ("On the CPU", CPU), ("On the GPU or the CPU", EITHER)], left=GUTTER)

    slots, lane = 6, 14.0
    slot = (RIGHT - GUTTER - 6) / slots
    fast = [("a", 0, 1, GPU), ("c", 1, 2, GPU), ("d", 2, 3, GPU), ("e", 3, 4, GPU)]
    # dashed boxes are idle time and discarded work
    for title, end, lanes in (
            ("Final video without acceleration", 6, (fast + [("idle", 4, 6, EITHER)], [("b", 0, 3, GPU), ("f", 3, 6, GPU)])),
            ("Final video with acceleration", 5, (fast + [("f, second attempt", 4, 5, GPU)], [("b", 0, 3, GPU), ("f, stopped", 3, 5, GPU)]))):
        y -= 26
        write(axes, MARGIN + 1, y, title, TITLE_SIZE, bold=True, align="left")
        end_x = GUTTER + end * slot + 1
        write(axes, end_x - 3, y, "batch ends", color=ON_CPU, align="right")
        lanes_top = y - 12
        for index, (name, jobs) in enumerate(zip(("Fast GPU", "Slow GPU"), lanes)):
            row_bottom = lanes_top - (index + 1) * lane - index * 5
            write(axes, GUTTER - 6, row_bottom + lane / 2, name, color=MUTED, align="right")
            for text, start, stop, kind in jobs:
                box(axes, GUTTER + start * slot + 1, row_bottom, (stop - start) * slot - 2, lane, text, kind=kind, dashed=text in ("idle", "f, stopped"),
                    size=LABEL_SIZE if len(text) > 12 else NAME_SIZE)
        y = lanes_top - 2 * lane - 5
        axes.plot([end_x, end_x], [y - 1, lanes_top + 15], color=ON_CPU, linewidth=0.9)
    return finish_canvas(figure, axes, y - 2)


def ui_benchmark():
    """The Qt benchmark, 144 timed cases and one score. Loading, pixel preparation and previews are outside the timers."""
    figure, axes = new_canvas()
    left, width, height, notes = 42.0, 176.0, 18.0, 228.0

    def step(top, name, note, kind=EITHER):
        box(axes, left, top - height, width, height, name, kind=kind)
        write(axes, notes, top - height / 2, note, color=MUTED, align="left")
        return top - height

    y = step(0, "Set up the backend", "The selected GPU or the CPU")
    down(axes, left + width / 2, y, y - GAP, EITHER)
    lane_top = y - GAP
    y = lane_top - 17
    write(axes, MARGIN + 9, lane_top - 9, "Repeated for 144 cases", NAME_SIZE, bold=True, align="left")
    write(axes, notes, lane_top - 9, "6 images, 4 values of p and 6 PSNR levels", color=MUTED, align="left")
    steps = (("Prepare the next case", "Load the image if needed, set p and the PSNR", EITHER),
             ("Embed the watermark", "Repeat, wait for the GPU, record the FPS", GPU),
             ("Prepare the detection pixels", "Convert once", EITHER),
             ("Detect the watermark", "Repeat, read the correlation, record the FPS", GPU),
             ("Show the preview and the results", "Update the timing, the correlation and the progress", EITHER))
    lane_bottom = y - len(steps) * height - (len(steps) - 1) * GAP - 7
    outline(axes, MARGIN, lane_bottom, RIGHT - MARGIN, lane_top - lane_bottom, ("white", MUTED), dashed=True)
    middles = []
    for index, (name, note, kind) in enumerate(steps):
        if index:
            down(axes, left + width / 2, y, y - GAP, EITHER)
            y -= GAP
        middles.append(y - height / 2)
        y = step(y, name, note, kind)
    back = MARGIN + 20
    route(axes, [(left - CLEAR, middles[-1]), (back, middles[-1]), (back, middles[0]), (left - CLEAR, middles[0])], ON_GPU)
    write(axes, back - 7, (middles[0] + middles[-1]) / 2, "next case", color=ON_GPU, rotation=90)
    down(axes, left + width / 2, lane_bottom, lane_bottom - GAP, EITHER)
    y = lane_bottom - GAP
    height_score = 26.0
    box(axes, left, y - height_score, width, height_score, r"Score = round$\,(10\,\sqrt{E \cdot D}\,)$", kind=EITHER, size=TITLE_SIZE)
    write(axes, notes, y - 8, "E is the geometric mean of the embedding FPS,", color=MUTED, align="left")
    write(axes, notes, y - 18.5, "D is the geometric mean of the detection FPS", color=MUTED, align="left")
    y -= height_score + 12
    key(axes, y, [("Timed", GPU), ("Not timed", EITHER)], left=left)
    return finish_canvas(figure, axes, y - 5)


DIAGRAMS = {
    "image-pipeline.svg": ("Image watermarking", image_pipeline),
    "video-pipeline.svg": ("Video watermarking", video_pipeline),
    "video-architecture.svg": ("Inside one video worker", video_architecture),
    "batch-architecture.svg": ("Multi-GPU batches", batch_architecture),
    "ui-benchmark.svg": ("The Qt benchmark", ui_benchmark),
}


def render(title, factory) -> str:
    buffer = io.StringIO()
    save_svg(factory(), buffer, title, factory.__doc__)
    # matplotlib leaves spaces at the end of some lines
    return "\n".join(line.rstrip() for line in buffer.getvalue().splitlines()) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="check SVGs without writing")
    options = parser.parse_args()
    stale = []
    if not options.check:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, (title, factory) in DIAGRAMS.items():
        path = OUTPUT / name
        data = render(title, factory)
        if options.check:
            if not path.exists() or path.read_text(encoding="utf-8") != data:
                stale.append(name)
        else:
            path.write_text(data, encoding="utf-8", newline="\n")
            print(f"Wrote {path.relative_to(ROOT).as_posix()}")
    if stale:
        parser.exit(1, "Outdated diagrams: " + ", ".join(stale) + "\nRun python tools/generate_diagrams.py\n")
    if options.check:
        print(f"All {len(DIAGRAMS)} architecture diagrams are current.")


if __name__ == "__main__":
    main()
