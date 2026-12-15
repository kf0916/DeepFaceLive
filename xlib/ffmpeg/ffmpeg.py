import json
import subprocess
from typing import Union

def run(args, pipe_stdin=False, pipe_stdout=False, pipe_stderr=False, quiet_stderr=False) -> Union[subprocess.Popen,None]:
    """
    run ffmpeg process

    returns Popen class if success
    otherwise None
    """
    args = ['ffmpeg'] + args

    stdin_stream = subprocess.PIPE if pipe_stdin else None
    stdout_stream = subprocess.PIPE if pipe_stdout else None
    stderr_stream = subprocess.PIPE if pipe_stderr else None

    if quiet_stderr and not pipe_stderr:
        stderr_stream = subprocess.DEVNULL

    try:
        return subprocess.Popen(args, stdin=stdin_stream, stdout=stdout_stream, stderr=stderr_stream)
    except Exception as e:
        print('ffmpeg exception: ', e)
    return None


def count_packets(filename, stream_type='v', stream_idx=0):
    """
    demux the file and count packets of the specified stream.
    Only demuxing is performed, decoding is not needed, so it is fast.

    returns int or None if failed
    """
    args = ['ffprobe', '-v', 'error',
            '-select_streams', f'{stream_type}:{stream_idx}',
            '-count_packets',
            '-show_streams',
            '-show_entries', 'stream=nb_read_packets',
            '-of', 'json', filename]

    try:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = p.communicate()
        streams = json.loads(out.decode('utf-8')).get('streams', [])
        if len(streams) != 0:
            nb_read_packets = streams[0].get('nb_read_packets', None)
            if nb_read_packets is not None:
                return int(nb_read_packets)
    except Exception:
        pass
    return None


def probe(filename):
    """Run ffprobe on the specified file and return a JSON representation of the output.

    Raises:
        Exception if ffprobe returns a non-zero exit code,
    """
    args = ['ffprobe', '-show_format', '-show_streams', '-of', 'json', filename]

    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    if p.returncode != 0:
        raise Exception('ffprobe', out, err)
    return json.loads(out.decode('utf-8'))

def probe(filename):
    """Run ffprobe on the specified file and return a JSON representation of the output.

    Raises:
        Exception if ffprobe returns a non-zero exit code,
    """
    args = ['ffprobe', '-show_format', '-show_streams', '-of', 'json', filename]
    #'-count_frames',

    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    if p.returncode != 0:
        raise Exception('ffprobe', out, err)
    return json.loads(out.decode('utf-8'))

