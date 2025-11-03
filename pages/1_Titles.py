import streamlit as st

from tools.uploadTools import uploadVideo, removeTitle
from tools.searchTools import getAllTitles, connect_db

st.set_page_config(page_title="Titles", page_icon=":clapper:")

tab1, tab2 = st.tabs(["Titles", "Database"])

with tab1:

    st.title("Searchable Titles")

    st.write("Below are the currently available Search Titles: ")

    c = st.container()
    with c:
        titles = getAllTitles()
        if titles:
            cols = st.columns(3)
            for i, title in enumerate(titles):
                tile = cols[i % 3].container(border=True)
                tile.write(title['title'])
                tile.caption(title['brand'])
                tile.caption(title['title_id'])
                tile.button("remove", on_click=removeTitle,
                            args=[title['title_id']], key=i)
            # for title in titles:
            #     st.write(title)
        else:
            st.write("No Titles Available")

    st.divider()

    upload = st.button("Upload New Titles", type="primary")

    @st.experimental_dialog("Upload New Title")
    def uploadTitle():
        title = st.text_input("Title", placeholder="ex. 'Top Gun'",
                              label_visibility='collapsed')
        brand_list = ['None', ]  # add your brands/labels here
        brand = st.selectbox('Brand', brand_list)
        videoPath = st.text_input("Video Path",
                                  placeholder="ex. 'path/to/video.mov'",
                                  label_visibility='collapsed')
        cap = st.toggle("Upload Captions?", value=False)
        captionPath = None
        if cap:
            captionPath = st.text_input("Caption Path",
                                        placeholder="ex. 'path/to/caps.csv'",
                                        label_visibility='collapsed')

        if st.button("Upload", type="primary"):
            uploaded = uploadVideo(title, brand, videoPath, captionPath)
            if uploaded:
                st.success("Upload Successful")
            elif uploaded is False:
                st.error("Video Already Exists")

    if upload:
        uploadTitle()

with tab2:
    st.title("Database")
    st.write("Here is the current database:")

    db, frames, titles, clips = connect_db()

    st.write(titles.to_pandas())
    st.write(clips.to_pandas())
    st.write(frames.to_pandas())
