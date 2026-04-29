import streamlit as st
import pandas as pd
from src.recommender import RecommenderSystem

# --- UI Configuration ---
st.set_page_config(
    page_title="VibeTuner V2 - AI Album Recommender",
    page_icon="🎧",
    layout="wide"
)

# Custom CSS for Glassmorphism & V2 Aesthetics
st.markdown("""
<style>
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3 { color: #58a6ff; }
    
    .glass-card {
        background: rgba(22, 27, 34, 0.7);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 30px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 25px;
        transition: transform 0.3s ease;
    }
    .glass-card:hover {
        transform: translateY(-5px);
    }
    
    .genre-badge {
        background: linear-gradient(135deg, #ff4b4b, #ff8c00);
        color: white;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85em;
        font-weight: bold;
        display: inline-block;
        margin-bottom: 15px;
    }
    
    .album-cover {
        border-radius: 15px;
        box-shadow: 0 10px 20px rgba(0,0,0,0.4);
        width: 100%;
        max-width: 350px;
        margin: 0 auto;
        display: block;
    }
</style>
""", unsafe_allow_html=True)


# --- State Initialization ---
@st.cache_resource
def load_recommender():
    return RecommenderSystem(data_path="data/albums.csv")

try:
    recommender = load_recommender()
except Exception as e:
    st.error(f"Failed to load the recommender system. Error: {e}")
    st.stop()

if 'user_vector' not in st.session_state:
    st.session_state.user_vector = None
if 'seen_ids' not in st.session_state:
    st.session_state.seen_ids = set()
if 'current_suggestion' not in st.session_state:
    st.session_state.current_suggestion = None
if 'history' not in st.session_state:
    st.session_state.history = []
if 'playlist' not in st.session_state:
    st.session_state.playlist = []
if 'discovery_mode' not in st.session_state:
    st.session_state.discovery_mode = "Safe Bet"

# --- Main App ---
st.title("🎧 VibeTuner")
st.markdown("Your personal AI music curator. Discover sounds tailored to your evolving taste.")

# Step 1: Initial Preference Input
if st.session_state.user_vector is None:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.header("What's your current vibe?")
    user_input = st.text_area("Describe your favorite genres, artists, or the mood you're in:", 
                              placeholder="e.g., I'm looking for high energy electronic beats or some relaxing jazz...")
    
    if st.button("Start Discovering", type="primary", use_container_width=True):
        if user_input.strip() == "":
            st.warning("Please enter some text to get started!")
        else:
            with st.spinner("Decoding your musical DNA..."):
                st.session_state.user_vector = recommender.get_initial_user_vector(user_input)
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# Step 2: Main Dashboard (Suggestion & Analytics)
else:
    col_main, col_sidebar = st.columns([2, 1], gap="large")
    
    with col_main:
        # Discovery Mode Toggle
        st.session_state.discovery_mode = st.radio(
            "Discovery Mode", 
            ["Safe Bet", "Wildcard"], 
            horizontal=True,
            help="Safe Bet: Closest matches to your vibe. Wildcard: Injects randomness for serendipitous discovery."
        )
        
        # Generate new suggestion
        if st.session_state.current_suggestion is None:
            suggestion = recommender.suggest_next(
                st.session_state.user_vector, 
                st.session_state.seen_ids,
                mode=st.session_state.discovery_mode
            )
            if suggestion:
                st.session_state.current_suggestion = suggestion
                st.session_state.seen_ids.add(suggestion['id'])
            else:
                st.info("You've explored the entire catalog! Check out your Playlist in the sidebar.")
                if st.button("Start Over"):
                    st.session_state.clear()
                    st.rerun()

        # Display Current Suggestion
        if st.session_state.current_suggestion:
            sug = st.session_state.current_suggestion
            
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            col_img, col_info = st.columns([1, 1.5])
            
            with col_img:
                try:
                    st.image(sug['image_path'], use_column_width=True, classes="album-cover")
                except Exception:
                    # Fallback if image doesn't load
                    st.info("No Cover Art")
            
            with col_info:
                st.markdown(f'<span class="genre-badge">{sug["genre"]}</span>', unsafe_allow_html=True)
                
                if sug.get("matched_intent"):
                    intents = " & ".join(sug["matched_intent"])
                    st.markdown(f'<span style="background: rgba(255,255,255,0.1); padding: 5px 10px; border-radius: 10px; font-size: 0.8em; margin-left: 10px;">✨ {intents}</span>', unsafe_allow_html=True)
                    
                st.markdown(f"<h1>{sug['album_name']}</h1>", unsafe_allow_html=True)
                st.markdown(f"<h3>by {sug['artist_name']}</h3>", unsafe_allow_html=True)
                st.markdown(f"<p style='font-size:1.1em; font-style:italic;'>{sug['description']}</p>", unsafe_allow_html=True)
                
            # End of col_info
            
            st.divider()
            st.markdown("#### Your Verdict:")
            
            # Granular Feedback Row 1 (Positive)
            fb_c1, fb_c2 = st.columns(2)
            with fb_c1:
                if st.button("🔥 Love it!", use_container_width=True):
                    st.session_state.user_vector = recommender.update_user_profile(
                        st.session_state.user_vector, sug['embedding'], "Love it!"
                    )
                    st.session_state.history.append(f"Loved: {sug['album_name']}")
                    st.session_state.playlist.append(sug)
                    st.session_state.current_suggestion = None
                    st.rerun()
            with fb_c2:
                if st.button("🎸 More of this Artist", use_container_width=True):
                    st.session_state.user_vector = recommender.update_user_profile(
                        st.session_state.user_vector, sug['embedding'], "More of this Artist"
                    )
                    st.session_state.history.append(f"Liked Artist: {sug['artist_name']}")
                    st.session_state.playlist.append(sug)
                    st.session_state.current_suggestion = None
                    st.rerun()
                    
            # Granular Feedback Row 2 (Negative)
            fb_c3, fb_c4 = st.columns(2)
            with fb_c3:
                if st.button("👎 Not my vibe", use_container_width=True):
                    st.session_state.user_vector = recommender.update_user_profile(
                        st.session_state.user_vector, sug['embedding'], "Not my vibe"
                    )
                    st.session_state.history.append(f"Disliked: {sug['album_name']}")
                    st.session_state.current_suggestion = None
                    st.rerun()
            with fb_c4:
                if st.button("🔄 Change the Genre", use_container_width=True):
                    st.session_state.user_vector = recommender.update_user_profile(
                        st.session_state.user_vector, sug['embedding'], "Change the Genre"
                    )
                    st.session_state.history.append(f"Avoid Genre: {sug['genre']}")
                    st.session_state.current_suggestion = None
                    st.rerun()
                        
            st.markdown('</div>', unsafe_allow_html=True)

    with col_sidebar:
        # Vibe Analytics Dashboard
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📊 Your Vibe Profile")
        analytics = recommender.get_vibe_analytics(st.session_state.user_vector)
        
        # Sort and display progress bars for top genres
        sorted_analytics = sorted(analytics.items(), key=lambda x: x[1], reverse=True)
        
        top_genre = sorted_analytics[0][0]
        st.markdown(f"**Persona:** The {top_genre} Enthusiast")
        
        for genre, score in sorted_analytics:
            st.write(f"{genre}")
            st.progress(int(score))
            
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Playlist Section
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("💾 My Collection")
        if not st.session_state.playlist:
            st.caption("No albums saved yet.")
        else:
            for item in st.session_state.playlist:
                st.markdown(f"- **{item['album_name']}** by {item['artist_name']}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        if st.button("Reset Session", use_container_width=True):
            st.session_state.clear()
            st.rerun()
