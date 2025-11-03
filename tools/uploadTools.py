import lancedb
from lancedb.pydantic import Vector, LanceModel
import subprocess
import csv
import cv2
from datetime import timedelta, datetime
from contextlib import contextmanager
import time
from PIL import Image
from imagehash import phash


from tools.ffmpegTools import extractAudio, detectSceneChanges
from tools.openAITools import getTranscription, embed_text, embed_frames, \
    set_trained_model


# Define the database schema
class Frame(LanceModel):
    vector: Vector(768)
    clip_id: str


class Title(LanceModel):
    title: str
    title_id: str
    brand: str
    video_path: str
    caption_path: str


class Clip(LanceModel):
    clip_id: str
    title_id: str
    start_time: float
    end_time: float
    caption: str
    vector: Vector(768)


@contextmanager
def VideoCapture(*args, **kwargs):
    cap = cv2.VideoCapture(*args, **kwargs)
    try:
        yield cap
    finally:
        cap.release()


def getLaplacian(frame):
    grey = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return cv2.Laplacian(grey, cv2.CV_64F).var()


# Create or connect to the database
def create_db(path="./data/db"):
    db = lancedb.connect(path)
    names = db.table_names()
    if 'frames' not in names:
        db.create_table('frames', schema=Frame,)
    if 'titles' not in names:
        db.create_table('titles', schema=Title,)
    if 'clips' not in names:
        db.create_table('clips', schema=Clip,)
    return db


def getCaptions(captionPath):
    with open(captionPath, mode='r') as file:
        fields = ['num', 'start', 'end', 'text']
        reader = csv.DictReader(file, fieldnames=fields)
        captions = []
        reader.__next__()
        for each in reader:
            row = {}
            for field in fields:
                if field == 'start' or field == 'end':
                    t = datetime.strptime(each[field], "%H:%M:%S:%f")
                    delta = timedelta(hours=t.hour, minutes=t.minute,
                                      seconds=t.second).total_seconds()
                    row[field] = delta
                else:
                    row[field] = each[field]
            captions.append(row)
    return captions


def getOverlap(start, end, captions):
    text = ""

    for caption in captions:
        caption_start = caption['start']
        caption_end = caption['end']
        caption_text = caption['text']

        if start <= caption_start and end >= caption_end:
            text += caption_text + " "
        elif start >= caption_start and end <= caption_end:
            text += caption_text + " "
        elif start <= caption_start and end >= caption_start:
            text += caption_text + " "
        elif start <= caption_end and end >= caption_end:
            text += caption_text + " "

    return text


def uploadClips(db, title_id, captions, videoPath):
    scenes = detectSceneChanges(videoPath)

    print("adding clips to db")
    clips = db.open_table('clips')

    clip_list = []

    with VideoCapture(videoPath) as vidcap:
        frame_rate = vidcap.get(cv2.CAP_PROP_FPS)

        for i in range(len(scenes) - 1):
            start = scenes[i] / frame_rate
            end = scenes[i+1] / frame_rate

            caption = getOverlap(start, end, captions)

            embedding = embed_text(caption)

            clip_id = title_id + "_" + str(i)

            new_clip = Clip(clip_id=clip_id, title_id=title_id,
                            start_time=start, end_time=end, caption=caption,
                            vector=embedding)
            clip_list.append(new_clip)

            frames = db.open_table('frames')
            frame_list = []
            if scenes[i+1] - scenes[i] <= 1:
                continue
            frame = []
            hashes = []
            lpvs = []
            while not vidcap.isOpened():
                vidcap = cv2.VideoCapture(videoPath)
            success, image = vidcap.read()
            while (success and
                   (vidcap.get(cv2.CAP_PROP_POS_FRAMES) < scenes[i+1])):
                color = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                frame.append(color)
                img = Image.fromarray(color)
                hashes.append(phash(img))
                lpvs.append(getLaplacian(color))

                # Read the next frame from the video
                success, image = vidcap.read()

            best_frames = []
            tempLP = 0
            tempBest = 0
            for j in range(len(hashes) - 1):
                if hashes[j] - hashes[j+1] < 2:
                    if lpvs[j] > tempLP:
                        tempLP = lpvs[j]
                        tempBest = j
                else:
                    best_frames.append(frame[tempBest])
                    tempLP = 0
                    tempBest = j + 1

            frame = best_frames

            print(f"embedding {len(frame)} frames for clip {i}")
            frame_embeddings = embed_frames(frame)
            for frame in frame_embeddings:
                new_frame = Frame(vector=frame[0], clip_id=clip_id)
                frame_list.append(new_frame)
            print(f"adding {len(frame_list)} frames to {clip_id}")
            frames.add(frame_list)
        print(f"adding {len(clip_list)} clips to {title_id}")
        clips.add(clip_list)


def timedUploadClips(db, title_id, captions, videoPath):
    scene_start = time.perf_counter()
    scenes = detectSceneChanges(videoPath)
    scene_end = time.perf_counter()
    print(f"Time taken for Scene Detection: {scene_end - scene_start:.2f}s")

    print("adding clips to db")
    clips = db.open_table('clips')

    clip_list = []

    with VideoCapture(videoPath) as vidcap:
        frame_rate = vidcap.get(cv2.CAP_PROP_FPS)

        embed_start = time.perf_counter()

        for i in range(len(scenes) - 1):
            start = scenes[i] / frame_rate
            end = scenes[i+1] / frame_rate

            caption = getOverlap(start, end, captions)

            embedding = embed_text(caption)

            clip_id = title_id + "_" + str(i)

            new_clip = Clip(clip_id=clip_id, title_id=title_id,
                            start_time=start, end_time=end, caption=caption,
                            vector=embedding)
            clip_list.append(new_clip)

            frames = db.open_table('frames')
            frame_list = []
            if scenes[i+1] - scenes[i] <= 1:
                continue
            frame = []
            hashes = []
            lpvs = []
            while not vidcap.isOpened():
                vidcap = cv2.VideoCapture(videoPath)
            success, image = vidcap.read()
            while (success and
                   (vidcap.get(cv2.CAP_PROP_POS_FRAMES) < scenes[i+1])):
                color = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                frame.append(color)
                img = Image.fromarray(color)
                hashes.append(phash(img))
                lpvs.append(getLaplacian(color))

                # Read the next frame from the video
                success, image = vidcap.read()

            best_frames = []
            tempLP = 0
            tempBest = 0
            for j in range(len(hashes) - 1):
                if hashes[j] - hashes[j+1] < 2:
                    if lpvs[j] > tempLP:
                        tempLP = lpvs[j]
                        tempBest = j
                else:
                    best_frames.append(frame[tempBest])
                    tempLP = 0
                    tempBest = j + 1
            print("Frames before filtering: " + str(len(frame)))
            print("Frames after filtering: " + str(len(best_frames)))
            frame = best_frames

            print(f"embedding {len(frame)} frames for clip {i}")
            frame_embeddings = embed_frames(frame)
            for frame in frame_embeddings:
                new_frame = Frame(vector=frame[0], clip_id=clip_id)
                frame_list.append(new_frame)

            print(f"adding {len(frame_list)} frames to {clip_id}")
            frames.add(frame_list)

        embed_end = time.perf_counter()
        print("Time taken for extraction, filtering, and embedding: " +
              f"{embed_end - embed_start:.2f}s")

        print(f"adding {len(clip_list)} clips to {title_id}")
        clips.add(clip_list)


def uploadVideo(title, brand, videoPath, captionPath=None):
    audioPath = 'temp.wav'

    # Connect to the database
    db = lancedb.connect("./data/db")
    titles = db.open_table('titles')

    title_id = title.lower().replace(' ', '_')

    t_str = (f'title_id = "{title_id}"',)
    v_str = (f'video_path = "{videoPath}"',)
    combo = " OR ".join(t_str + v_str)
    list = titles.search().where(combo, prefilter=True).to_arrow().to_pylist()
    if (len(list) > 0):
        return False

    if captionPath is None:
        captionPath = ""
        extractAudio(videoPath, audioPath)
        transcipt = getTranscription(audioPath)

        # 0.682 is the threshold found from Top Gun testing
        captions = transcipt['segments']
        subprocess.run(['rm', audioPath])
    else:
        captions = getCaptions(captionPath)

    # For some reason you can't add a single item to the database, add temp
    # then remove it

    print(f"Creating Title {title} with ID {title_id}")

    new_title = [Title(title=title, title_id=title_id, brand=brand,
                       video_path=videoPath,
                       caption_path=captionPath),
                 Title(title="temp", title_id="temp", brand=brand,
                       video_path="temp",
                       caption_path="temp")]
    titles.add(new_title)
    titles.delete('title_id = "temp"')

    uploadClips(db, title_id, captions, videoPath)

    return True


def timedUploadVideo(title, brand, videoPath, captionPath=None):
    audioPath = 'temp.wav'

    # Connect to the database
    db = lancedb.connect("./data/test-db")
    titles = db.open_table('titles')

    title_id = title.lower().replace(' ', '_')

    t_str = (f'title_id = "{title_id}"',)
    v_str = (f'video_path = "{videoPath}"',)
    combo = " OR ".join(t_str + v_str)
    list = titles.search().where(combo, prefilter=True).to_arrow().to_pylist()
    if (len(list) > 0):
        return False

    if captionPath is None:
        captionPath = ""
        extractAudio(videoPath, audioPath)
        whisp_start = time.perf_counter()
        transcipt = getTranscription(audioPath)
        whisp_end = time.perf_counter()
        print(f"Time taken for Whisper: {whisp_end - whisp_start:.2f}s")

        # 0.682 is the threshold found from Top Gun testing
        captions = transcipt['segments']
        subprocess.run(['rm', audioPath])
    else:
        captions = getCaptions(captionPath)

    # For some reason you can't add a single item to the database, add temp
    # then remove it

    print(f"Creating Title {title} with ID {title_id}")

    new_title = [Title(title=title, title_id=title_id, brand=brand,
                       video_path=videoPath,
                       caption_path=captionPath),
                 Title(title="temp", title_id="temp", brand=brand,
                       video_path="temp",
                       caption_path="temp")]
    titles.add(new_title)
    titles.delete('title_id = "temp"')

    timedUploadClips(db, title_id, captions, videoPath)

    return True


def trainedUploadVideo(title, brand, videoPath, captionPath=None):
    print("uploading video")
    timedUploadVideo(title, brand, videoPath, captionPath)


# removes a title from the database, if you want to clear the db,
# just delete the db folder
def removeTitle(title_id):
    db = lancedb.connect("./data/db")
    titles = db.open_table('titles')
    clips = db.open_table('clips')
    frames = db.open_table('frames')

    title_clips = clips.search().where(f'title_id = "{title_id}"')\
                                .to_arrow().to_pylist()
    for clip in title_clips:
        frames.delete(f'clip_id = "{clip["clip_id"]}"')
    clips.delete(f'title_id = "{title_id}"')
    titles.delete(f'title_id = "{title_id}"')

    return
