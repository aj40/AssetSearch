import streamlit as st

from datetime import timedelta

from tools.searchTools import (SemanticHybridSearch,
                               VisualSearch,
                               CaptionKeywordSearch, getAllTitles)

from tools.ffmpegTools import getVid


def clear_results():
    if 'results' in st.session_state:
        st.session_state.results.clear()


@st.experimental_dialog("Full Clip")
def expandClip(result, temp_vid):

    st.video(result['video_path'],
             start_time=result['start_time'],
             end_time=result['end_time'])
    st.write(result['title'])
    st.write(round((result['score'] * 100), 2))
    if result['caption']:
        st.caption('...' + result['caption'])
    if result['vis_score'] != 'None':
        st.write('Visual Distance:')
        st.write(round((result['vis_score'] * 100), 2))
    if result['cap_score'] != 'None':
        st.write('Caption Distance:')
        st.write(round((result['cap_score'] * 100), 2))
    time, exp = st.columns(2)
    with time:
        st.caption(('Start: ' +
                    str(timedelta(seconds=int(result['start_time'])))))
    with exp:
        st.download_button("Download", temp_vid, result['title']+'_' +
                           str(int(result['start_time']))+'_' +
                           str(int(result['end_time']))+".mp4")


def build_results(results):
    cols = st.columns(3)
    for i, result in enumerate(results):
        if i < 15:
            with cols[i % 3]:
                c = st.container(border=True)
                with c:
                    temp_vid = f"temp_{i}.mp4"
                    getVid(result['video_path'], result['start_time'],
                           result['end_time'], temp_vid)
                    st.video(temp_vid)
                    st.write(result['title'])
                    st.write(round((result['score'] * 100), 2))
                    if result['caption']:
                        st.caption('...' + result['caption'][0:100]
                                   + '...')
                    time, exp = st.columns(2)
                    with time:
                        st.caption(('Start: ' +
                                    str(timedelta(seconds=int(
                                        result['start_time'])))))
                    with exp:
                        st.button("Expand", key=i, on_click=expandClip,
                                  args=[result, temp_vid])


st.set_page_config(page_title="OpenAI Video Search",
                   page_icon=":clapper:")

st.title("OpenAI Video Search")

st.write(" Search below"
         + " with semantic search for images and videos, or explore the" +
           " searchable titles using the sidebar.")

type = st.selectbox("Search Type", ["Hybrid Search", "Visual Only",
                                    "Audio Only"],
                    on_change=clear_results)

st.divider()
col1, col2 = st.columns(2)
allTitles = getAllTitles()
brand_list = ['All', ]  # add your brands/labels here
with col1:
    brand = st.selectbox('Brand', brand_list, on_change=clear_results)

filtered_titles = ['All']
if brand == 'All':
    temp = [x['title'] for x in allTitles]
    filtered_titles += temp
else:
    temp = [x['title'] for x in
            filter(lambda x: x['brand'] == brand, allTitles)]
    filtered_titles += temp

with col2:
    title = st.selectbox('Titles', filtered_titles, on_change=clear_results)

st.write("Help me find...")
col1, col2 = st.columns([7, 1])
with col1:
    query = st.text_input("Help me find...", placeholder="ex. 'dog'",
                          label_visibility='collapsed')
with col2:
    search = st.button("Search", type="primary")

c = st.container()

if search and query:
    with c:
        if type == "Hybrid Search":
            st.session_state.results = SemanticHybridSearch(query, brand,
                                                            title)
        # elif type == "Keyword Hybrid":
        #   st.session_state.results = KeywordHybridSearch(query, brand, title)
        elif type == "Visual Only":
            st.session_state.results = VisualSearch(query, brand, title)
        # elif type == "Caption Semantic":
        #   st.session_state.results = CaptionSemanticSearch(query, brand,
        #                                                     title)
        elif type == "Audio Only":
            st.session_state.results = CaptionKeywordSearch(query, brand,
                                                            title)
        else:
            st.write("Invalid Search Type")

if 'results' in st.session_state and st.session_state.results:
    build_results(st.session_state.results)
