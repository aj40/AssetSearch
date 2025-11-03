import ffmpeg
import subprocess
import cv2


# Extract audio from video
def extractAudio(video_path, audio_path):
    (
        ffmpeg.input(video_path)
        .output(audio_path)
        .run()
    )


def detectSceneChanges(video_path, threshold=0.2):

    cmd_file = video_path
    if ' ' in cmd_file:
        cmd_file.replace(' ', '\\ ')

    print(f'working on {video_path}')

    cmd1 = [
        'ffmpeg',
        '-i', cmd_file,
        '-filter:v', f'select=\'gt(scene\\,{threshold}),showinfo\'',
        '-f', 'mp4', 'temp.mp4', '2>&1', '|', 'grep', 'showinfo',
        '|', 'grep', 'frame=\'[\\ 0-9.]*\'',  '-o', '|',
        'grep', '\'[0-9.]*\'', '-o',
    ]
    cmd1 = " ".join(cmd1)
    # Run FFmpeg command
    proc = subprocess.run(cmd1, shell=True, capture_output=True)

    print("scene split done for ", video_path)
    # get the frames from the grep output and split them into a list
    scene_changes = proc.stdout.split()
    scene_changes = [int(x.decode()) for x in scene_changes]
    subprocess.run('rm temp.mp4', shell=True)

    scene_changes = [0] + scene_changes

    vidcap = cv2.VideoCapture(video_path)
    length = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    scene_changes.append(length)
    vidcap.release()

    scene_changes = list(set(scene_changes))  # remove duplicates
    scene_changes.sort()  # sort the list

    print(f"scene changes: {scene_changes}")

    return scene_changes


def getVid(video_path, start_time, end_time, vid_path):
    (
        ffmpeg.input(video_path, ss=start_time)
        .output(vid_path, t=end_time-start_time)
        .run(overwrite_output=True)
    )
