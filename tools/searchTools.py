import lancedb

from tools.uploadTools import create_db
from tools.openAITools import embed_text


# Connect to the database
def connect_db():
    db = lancedb.connect("./data/db")
    frames = db.open_table('frames')
    titles = db.open_table('titles')
    clips = db.open_table('clips')
    return db, frames, titles, clips


def connect_db_test():
    db = lancedb.connect("./data/test-db")
    frames = db.open_table('frames')
    titles = db.open_table('titles')
    clips = db.open_table('clips')
    return db, frames, titles, clips


def TestSearch(query):
    res = []
    db, frames, titles, clips = connect_db_test()
    query = embed_text(query)
    clip_ids = []
    clip_objs = []
    scores = []
    frame_list = frames.search(query).metric('cosine').limit(500).to_list()
    for frame in frame_list:
        if frame['clip_id'] not in clip_ids:
            clip_objs.append(clips.search()
                             .where(f'clip_id = "{frame["clip_id"]}"')
                             .to_list())
            clip_ids.append(frame['clip_id'])
            scores.append(frame['_distance'])

    for i, clip in enumerate(clip_objs):
        clip = clip[0]
        parent_title = (titles.search().select(['title', 'video_path'])
                        .where(f'title_id = "{clip["title_id"]}"')
                        .to_list())
        if len(parent_title) == 0:
            continue
        result = {'title': parent_title[0]['title'],
                  'clip_id': clip['clip_id'],
                  'score': scores[i],
                  'vis_score': scores[i],
                  'cap_score': 'None',
                  'caption': None,
                  'video_path': parent_title[0]['video_path'],
                  'start_time': clip['start_time'],
                  'end_time': clip['end_time']}
        res.append(result)
    return res


def SemanticHybridSearch(query, brand, title):

    vis_results = VisualSearch(query, brand, title)
    cap_results = CaptionSemanticSearch(query, brand, title)
    res = []

    for vis in vis_results:
        for cap in cap_results:
            if vis['clip_id'] == cap['clip_id']:
                print(f"VIS : {vis['score']}")
                print(f"CAP : {cap['score']}")
                res.append({'title': vis['title'],
                            'clip_id': vis['clip_id'],
                            # similarity score + similarity score
                            'score': ((1 - vis['score']) + (1 - cap['score'])),
                            'vis_score': vis['vis_score'],
                            'cap_score': cap['cap_score'],
                            'caption': cap['caption'],
                            'video_path': vis['video_path'],
                            'start_time': vis['start_time'],
                            'end_time': vis['end_time']})
                cap_results.remove(cap)
                vis_results.remove(vis)
                break

    for vis in vis_results:
        vis['score'] = 1 - vis['score']
        res.append(vis)
    for cap in cap_results:
        cap['score'] = 1 - cap['score']
        res.append(cap)

    res.sort(key=lambda x: x['score'], reverse=True)

    return res


def KeywordHybridSearch(query, brand, title):
    vis_results = VisualSearch(query, brand, title)
    cap_results = CaptionKeywordSearch(query, brand, title)
    res = []

    for vis in vis_results:
        for cap in cap_results:
            if vis['clip_id'] == cap['clip_id']:
                res.append({'title': vis['title'],
                            'clip_id': vis['clip_id'],
                            'score': ((1 - vis['score']) + cap['score']),
                            'vis_score': vis['vis_score'],
                            'cap_score': cap['cap_score'],
                            'caption': vis['caption'],
                            'video_path': vis['video_path'],
                            'start_time': vis['start_time'],
                            'end_time': vis['end_time']})
                cap_results.remove(cap)
                vis_results.remove(vis)
                break

    for vis in vis_results:
        vis['score'] = 1 - vis['score']
        res.append(vis)
    for cap in cap_results:
        res.append(cap)

    res.sort(key=lambda x: x['score'], reverse=True)

    return res


def VisualSearch(query, brand, title):
    searchable_titles = getSearchableTitles(brand, title)

    res = []
    db, frames, titles, clips = connect_db()
    query = embed_text(query)
    clip_ids = []
    clip_objs = []
    scores = []
    frame_list = frames.search(query).metric('cosine').limit(500).to_list()
    for frame in frame_list:
        if frame['clip_id'] not in clip_ids:
            clip_objs.append(clips.search()
                             .where(f'clip_id = "{frame["clip_id"]}"')
                             .to_list())
            clip_ids.append(frame['clip_id'])
            scores.append(frame['_distance'])

    clip_objs = [clip for clip in clip_objs if clip[0]['title_id']
                 in searchable_titles]

    for i, clip in enumerate(clip_objs):
        clip = clip[0]
        parent_title = (titles.search().select(['title', 'video_path'])
                        .where(f'title_id = "{clip["title_id"]}"')
                        .to_list())
        if len(parent_title) == 0:
            continue
        result = {'title': parent_title[0]['title'],
                  'clip_id': clip['clip_id'],
                  'score': scores[i],
                  'vis_score': scores[i],
                  'cap_score': 'None',
                  'caption': None,
                  'video_path': parent_title[0]['video_path'],
                  'start_time': clip['start_time'],
                  'end_time': clip['end_time']}
        res.append(result)
    return res


def CaptionSemanticSearch(query, brand, title):
    searchable_titles = getSearchableTitles(brand, title)

    res = []
    db, frames, titles, clips = connect_db()
    query = embed_text(query)
    clip_list = clips.search(query).metric('cosine').limit(500).to_list()
    clip_list = [clip for clip in clip_list if clip['title_id']
                 in searchable_titles]
    for clip in clip_list:
        parent_title = (titles.search().select(['title', 'video_path'])
                        .where(f'title_id = "{clip["title_id"]}"')
                        .to_list())
        if len(parent_title) == 0:
            continue
        result = {'title': parent_title[0]['title'],
                  'clip_id': clip['clip_id'],
                  'score': clip['_distance'],
                  'vis_score': 'None',
                  'cap_score': clip['_distance'],
                  'caption': clip['caption'],
                  'video_path': parent_title[0]['video_path'],
                  'start_time': clip['start_time'],
                  'end_time': clip['end_time']}
        res.append(result)

    return res


def CaptionKeywordSearch(query, brand, title):
    searchable_titles = getAllTitles()
    if brand != 'All':
        searchable_titles = [t['title_id'] for t in searchable_titles
                             if t['brand'] == brand]
    if title != 'All':
        searchable_titles = [t['title_id'] for t in searchable_titles
                             if t['title'] == title]
    if title == 'All' and brand == 'All':
        searchable_titles = [t['title_id'] for t in searchable_titles]

    res = []
    db, frames, titles, clips = connect_db()
    clips.create_fts_index("caption", replace=True)
    clip_list = clips.search(query.lower()).limit(500).to_list()
    clip_list = [clip for clip in clip_list if clip['title_id']
                 in searchable_titles]
    for clip in clip_list:
        parent_title = (titles.search().select(['title', 'video_path'])
                        .where(f'title_id = "{clip["title_id"]}"')
                        .to_list())
        if len(parent_title) == 0:
            continue
        result = {'title': parent_title[0]['title'],
                  'clip_id': clip['clip_id'],
                  'score': clip['score'],
                  'vis_score': 'None',
                  'cap_score': clip['score'],
                  'caption': clip['caption'],
                  'video_path': parent_title[0]['video_path'],
                  'start_time': clip['start_time'],
                  'end_time': clip['end_time']}
        res.append(result)

    return res


def getAllTitles():
    create_db()
    db, frames, titles, clips = connect_db()
    return titles.search().limit(500).to_list()


def getSearchableTitles(brand, title):
    searchable_titles = getAllTitles()
    if brand != 'All':
        if title == 'All':
            searchable_titles = [t['title_id'] for t in searchable_titles
                                 if t['brand'] == brand]
        else:
            searchable_titles = [t for t in searchable_titles
                                 if t['brand'] == brand]
    if title != 'All':
        searchable_titles = [t['title_id'] for t in searchable_titles
                             if t['title'] == title]
    if title == 'All' and brand == 'All':
        searchable_titles = [t['title_id'] for t in searchable_titles]

    return searchable_titles
