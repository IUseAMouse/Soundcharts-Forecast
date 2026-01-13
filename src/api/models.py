"""Pydantic models for Soundcharts API responses."""

from datetime import datetime

from pydantic import BaseModel, Field

# ============================================================================
# Genre Model
# ============================================================================


class Genre(BaseModel):
    """Genre model from Soundcharts API."""

    root: str
    sub: list[str] = Field(default_factory=list)


# ============================================================================
# Artist Models
# ============================================================================


class Artist(BaseModel):
    """Artist model from Soundcharts API."""

    uuid: str
    slug: str
    name: str
    app_url: str = Field(alias="appUrl")
    image_url: str | None = Field(default=None, alias="imageUrl")
    country_code: str | None = Field(default=None, alias="countryCode")
    web_url: str | None = Field(default=None, alias="webUrl")
    genres: list[Genre] = Field(default_factory=list)  # ← Changé ici
    isni: str | None = None
    career_stage: str | None = Field(default=None, alias="careerStage")
    growth_level: str | None = Field(default=None, alias="growthLevel")

    class Config:
        populate_by_name = True

    @property
    def genre_names(self) -> list[str]:
        """Get flattened list of all genre names (root + sub)."""
        names = []
        for genre in self.genres:
            names.append(genre.root)
            names.extend(genre.sub)
        return list(set(names))


class ArtistSearchResult(BaseModel):
    """Search result containing list of artists."""

    items: list[Artist]


# ============================================================================
# Instagram Models
# ============================================================================


class InstagramDataPoint(BaseModel):
    """Single data point for Instagram metrics."""

    date: datetime
    like_count: int | None = Field(default=None, alias="likeCount")
    follower_count: int | None = Field(default=None, alias="followerCount")
    following_count: int | None = Field(default=None, alias="followingCount")
    post_count: int | None = Field(default=None, alias="postCount")
    view_count: int | None = Field(default=None, alias="viewCount")

    class Config:
        populate_by_name = True


class InstagramRelated(BaseModel):
    """Related info for Instagram response."""

    artist: Artist
    platform: str
    last_crawl_date: datetime = Field(alias="lastCrawlDate")

    class Config:
        populate_by_name = True


class InstagramData(BaseModel):
    """Full Instagram audience response."""

    related: InstagramRelated
    items: list[InstagramDataPoint]


# ============================================================================
# Spotify Models
# ============================================================================


class SpotifyRetentionDataPoint(BaseModel):
    """Single data point for Spotify retention metrics."""

    date: datetime
    conversion_rate: float | None = Field(default=None, alias="conversionRate")
    followers: int | None = None
    listeners: int | None = None

    class Config:
        populate_by_name = True


class SpotifyRelated(BaseModel):
    """Related info for Spotify response."""

    artist: Artist
    platform: str
    last_crawl_date: datetime = Field(alias="lastCrawlDate")

    class Config:
        populate_by_name = True


class SpotifyRetentionData(BaseModel):
    """Full Spotify retention response."""

    related: SpotifyRelated
    items: list[SpotifyRetentionDataPoint]


# ============================================================================
# Stored Artist Metadata
# ============================================================================


class StoredArtistMetadata(BaseModel):
    """Metadata stored locally for an artist."""

    uuid: str
    slug: str
    name: str
    image_url: str | None = None
    country_code: str | None = None
    career_stage: str | None = None
    growth_level: str | None = None
    last_updated: datetime = Field(default_factory=datetime.now)
    instagram_last_date: datetime | None = None
    spotify_last_date: datetime | None = None

    @classmethod
    def from_artist(cls, artist: Artist) -> "StoredArtistMetadata":
        """Create metadata from an Artist object."""
        return cls(
            uuid=artist.uuid,
            slug=artist.slug,
            name=artist.name,
            image_url=artist.image_url,
            country_code=artist.country_code,
            career_stage=artist.career_stage,
            growth_level=artist.growth_level,
        )