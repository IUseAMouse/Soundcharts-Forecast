"""The Soundcharts time series the app reads, and the columns each one fills."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    endpoint: str
    columns: dict[str, str]  # field of the API -> column of the app
    default: bool = True  # fetched unless the user says otherwise


SOURCES: dict[str, Source] = {
    source.key: source
    for source in (
        Source(
            "spotify_listeners", "Spotify : auditeurs mensuels",
            "/api/v2/artist/{uuid}/streaming/spotify/listening",
            {"value": "spotify_listeners"},
        ),
        Source(
            "spotify_followers", "Spotify : followers",
            "/api/v2/artist/{uuid}/audience/spotify",
            {"followerCount": "spotify_followers"},
        ),
        Source(
            "instagram", "Instagram",
            "/api/v2/artist/{uuid}/audience/instagram",
            {
                "followerCount": "instagram_followers",
                "followingCount": "instagram_following",
                "postCount": "instagram_posts",
                "likeCount": "instagram_likes",
                "viewCount": "instagram_views",
            },
        ),
        Source(
            "tiktok", "TikTok",
            "/api/v2/artist/{uuid}/audience/tiktok",
            {
                "followerCount": "tiktok_followers",
                "postCount": "tiktok_posts",
                "likeCount": "tiktok_likes",
                "viewCount": "tiktok_views",
            },
        ),
        Source(
            "youtube", "YouTube",
            "/api/v2/artist/{uuid}/audience/youtube",
            {
                "followerCount": "youtube_subscribers",
                "postCount": "youtube_videos",
                "viewCount": "youtube_views",
            },
        ),
        Source(
            "playlists", "Playlists Spotify",
            "/api/v2/artist/{uuid}/playlist/reach/spotify",
            {
                "playlistCount": "playlist_count",
                "playlistReach": "playlist_reach",
                "playlistEditorialReach": "playlist_editorial_reach",
            },
        ),
        Source(
            "popularity", "Popularité Spotify",
            "/api/v2/artist/{uuid}/popularity/spotify",
            {"value": "spotify_popularity"},
            default=False,  # one point per day, hence many calls, for a proxy of the listeners
        ),
        Source(
            "score", "Score Soundcharts",
            "/api/v2/artist/{uuid}/soundcharts/score",
            {"scScore": "soundcharts_score", "fanbaseScore": "fanbase_score", "trendingScore": "trending_score"},
        ),
    )
}

METRIC_LABELS: dict[str, str] = {
    "spotify_listeners": "Auditeurs mensuels Spotify",
    "spotify_followers": "Followers Spotify",
    "spotify_popularity": "Popularité Spotify",
    "instagram_followers": "Followers Instagram",
    "instagram_following": "Abonnements Instagram",
    "instagram_posts": "Publications Instagram",
    "instagram_likes": "Likes Instagram",
    "instagram_views": "Vues Instagram",
    "tiktok_followers": "Followers TikTok",
    "tiktok_posts": "Publications TikTok",
    "tiktok_likes": "Likes TikTok",
    "tiktok_views": "Vues TikTok",
    "youtube_subscribers": "Abonnés YouTube",
    "youtube_videos": "Vidéos YouTube",
    "youtube_views": "Vues YouTube",
    "playlist_count": "Nombre de playlists",
    "playlist_reach": "Portée des playlists",
    "playlist_editorial_reach": "Portée des playlists éditoriales",
    "soundcharts_score": "Score Soundcharts",
    "fanbase_score": "Score fanbase",
    "trending_score": "Score tendance",
}


def metric_label(column: str) -> str:
    return METRIC_LABELS.get(column, column.replace("_", " ").capitalize())
