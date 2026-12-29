# Multimodal Fusion System - User Guide

## Overview

Welcome to the Multimodal Fusion System! This guide will help you upload, search, and retrieve information from audio and video content alongside traditional text documents.

## Table of Contents

1. [Getting Started](#getting-started)
2. [Uploading Audio Files](#uploading-audio-files)
3. [Uploading Video Files](#uploading-video-files)
4. [Searching Across Modalities](#searching-across-modalities)
5. [Retrieving Temporal Segments](#retrieving-temporal-segments)
6. [Using the Media Player](#using-the-media-player)
7. [Best Practices](#best-practices)
8. [Tips and Tricks](#tips-and-tricks)
9. [FAQ](#faq)

---

## Getting Started

### What is the Multimodal Fusion System?

The Multimodal Fusion System extends traditional document search to include audio and video content. You can:

- **Upload** audio files (interviews, podcasts, lectures)
- **Upload** video files (presentations, tutorials, meetings)
- **Search** across all content types with natural language
- **Retrieve** specific segments with timestamps
- **Play** media directly from search results

### System Requirements

**Supported Browsers:**
- Chrome 90+
- Firefox 88+
- Safari 14+
- Edge 90+

**Supported File Formats:**

**Audio:**
- MP3 (most common)
- WAV (high quality)
- M4A (Apple format)
- FLAC (lossless)
- OGG (open format)
- AAC (compressed)

**Video:**
- MP4 (most common)
- AVI (legacy format)
- MOV (Apple format)
- MKV (high quality)
- WEBM (web format)
- FLV (Flash video)

**File Size Limits:**
- Audio: Up to 500 MB (approximately 8 hours)
- Video: Up to 2 GB (approximately 2 hours at standard quality)

---

## Uploading Audio Files

### Step-by-Step Guide


#### 1. Navigate to File Manager

Click on **"File Manager"** in the navigation menu.

#### 2. Select Audio Upload

Click the **"Upload Audio"** button or drag and drop your audio file into the upload area.

#### 3. Choose Your File

Select an audio file from your computer. Supported formats: MP3, WAV, M4A, FLAC, OGG, AAC.

#### 4. Add Metadata (Optional)

You can add additional information:
- **Title**: Give your audio a descriptive title
- **Description**: Add context about the content
- **Tags**: Add keywords for easier searching
- **Date**: When was this recorded?

#### 5. Select Database

Choose which knowledge base to add this audio to. If you don't have one, create a new database first.

#### 6. Upload

Click **"Upload"** to start the process.

### What Happens After Upload?

The system will:

1. **Upload** your file to storage (usually takes a few seconds)
2. **Extract metadata** (duration, format, sample rate)
3. **Transcribe** the audio using AI speech recognition
4. **Identify speakers** (if multiple people are speaking)
5. **Generate embeddings** for semantic search
6. **Index** the content for searching

**Processing Time:**
- 5-minute audio: ~2-3 minutes
- 30-minute audio: ~10-15 minutes
- 2-hour audio: ~30-45 minutes

### Monitoring Progress

You'll see a progress bar showing:
- **Current stage**: What's being processed
- **Progress percentage**: How much is complete
- **Estimated time**: When it will finish

You can navigate away and come back later - processing continues in the background.

### Upload Tips

✅ **Do:**
- Use clear audio with minimal background noise
- Ensure speakers are audible
- Use standard formats (MP3, WAV)
- Add descriptive metadata

❌ **Don't:**
- Upload corrupted files
- Use extremely low bitrate audio (< 32 kbps)
- Upload files with heavy encryption
- Exceed the 500 MB limit

---

## Uploading Video Files

### Step-by-Step Guide

#### 1. Navigate to File Manager

Click on **"File Manager"** in the navigation menu.

#### 2. Select Video Upload

Click the **"Upload Video"** button or drag and drop your video file.

#### 3. Choose Your File

Select a video file from your computer. Supported formats: MP4, AVI, MOV, MKV, WEBM, FLV.

#### 4. Configure Frame Interval

**Frame Interval** determines how often the system analyzes video frames:

- **0.5 seconds**: High detail (recommended for fast-paced content)
  - Use for: Tutorials with screen recordings, sports, action videos
  - Processing time: Longer
  - Storage: More

- **1.0 seconds**: Standard (recommended for most content)
  - Use for: Lectures, presentations, interviews
  - Processing time: Moderate
  - Storage: Moderate

- **2.0 seconds**: Low detail (recommended for static content)
  - Use for: Talking head videos, podcasts with video
  - Processing time: Faster
  - Storage: Less

**Example:**
- 10-minute video at 0.5s interval: 1,200 frames analyzed
- 10-minute video at 1.0s interval: 600 frames analyzed
- 10-minute video at 2.0s interval: 300 frames analyzed

#### 5. Add Metadata (Optional)

Similar to audio, you can add:
- Title
- Description
- Tags
- Date
- Speaker/Presenter name

#### 6. Select Database

Choose your target knowledge base.

#### 7. Upload

Click **"Upload"** to start processing.

### What Happens After Upload?

The system will:

1. **Upload** your file to storage
2. **Extract metadata** (resolution, duration, frame rate, codec)
3. **Extract key frames** at your specified interval
4. **Analyze frames** using AI vision models
5. **Extract audio track** from the video
6. **Transcribe audio** (same as audio upload)
7. **Extract subtitles** if present in the video
8. **Generate unified embeddings** combining visual and audio features
9. **Index** everything for searching

**Processing Time:**
- 5-minute video: ~5-10 minutes
- 30-minute video: ~30-60 minutes
- 1-hour video: ~60-120 minutes

### Video Upload Tips

✅ **Do:**
- Use standard codecs (H.264 for video, AAC for audio)
- Ensure good video quality (720p or higher recommended)
- Use appropriate frame intervals for your content type
- Include subtitles if available (improves search accuracy)

❌ **Don't:**
- Upload videos with unusual codecs
- Use extremely high frame intervals (> 5s) - you'll miss content
- Upload videos without audio if speech is important
- Exceed the 2 GB limit

---

## Searching Across Modalities

### Basic Search

#### 1. Navigate to Search

Click on **"Search"** in the navigation menu.

#### 2. Enter Your Query

Type your question or search terms in natural language:

**Examples:**
- "What is machine learning?"
- "Explain neural networks"
- "How to implement authentication"
- "Discussion about climate change"

#### 3. View Results

Results will show content from all sources:
- 📄 Text documents
- 🎵 Audio files
- 🎬 Video files

Each result shows:
- **Content preview**: Excerpt of relevant content
- **Modality icon**: Type of source
- **Relevance score**: How well it matches your query
- **Timestamp**: For audio/video, where the content appears
- **Source**: Original file name

### Advanced Search

#### Filter by Modality

Click the **"Filter"** button and select which types of content to search:

- ☑️ Text only
- ☑️ Audio only
- ☑️ Video only
- ☑️ Any combination

**Use Cases:**
- Looking for a specific video? Filter to video only
- Want to hear someone explain it? Filter to audio only
- Need written documentation? Filter to text only

#### Adjust Number of Results

Use the **"Results"** slider to show more or fewer results:
- Minimum: 5 results
- Default: 10 results
- Maximum: 50 results

More results = more comprehensive but slower

#### Date Range Filter

Filter by when content was created:
- Last 7 days
- Last 30 days
- Last 90 days
- Custom range

### Understanding Search Results

#### Relevance Scores

Each result has a score from 0.0 to 1.0:
- **0.9 - 1.0**: Highly relevant (excellent match)
- **0.7 - 0.9**: Very relevant (good match)
- **0.5 - 0.7**: Moderately relevant (partial match)
- **< 0.5**: Less relevant (weak match)

#### Timestamps for Audio/Video

Audio and video results show timestamps:
- **Start time**: When the relevant content begins
- **End time**: When it ends
- **Duration**: Length of the segment

**Example:**
```
🎵 Audio Result
"Neural networks are computational models..."
⏱️ 2:15 - 2:42 (27 seconds)
📊 Score: 0.92
```

#### Thumbnails for Video

Video results include a thumbnail image from the relevant frame, helping you quickly identify the content.

### Search Tips

✅ **Do:**
- Use natural language questions
- Be specific in your queries
- Try different phrasings if you don't find what you need
- Use filters to narrow down results
- Check timestamps to find exact moments

❌ **Don't:**
- Use single keywords (be more descriptive)
- Expect exact phrase matching (system uses semantic search)
- Ignore lower-scored results (they might still be useful)

---

## Retrieving Temporal Segments

### What are Temporal Segments?

Temporal segments are specific time ranges in audio or video files where relevant content appears.

### Accessing Segments from Search

#### 1. Find Your Result

Search for content and find an audio or video result.

#### 2. Click "Play Segment"

Each audio/video result has a **"Play Segment"** button.

#### 3. View Segment Details

You'll see:
- **Playback controls**: Play, pause, seek
- **Transcript**: What was said in this segment
- **Timestamp**: Exact time range
- **Context**: Surrounding content

### Direct Segment Retrieval

If you know the file and time range:

#### 1. Go to File Details

Navigate to the file in File Manager and click on it.

#### 2. Use Timeline

Drag the timeline slider to the time range you want.

#### 3. Click "Extract Segment"

The system will:
- Generate a playback URL for that specific time range
- Show the transcript for that segment
- Display any visual content (for video)

### Sharing Segments

You can share specific segments with others:

#### 1. Get Segment Link

Click **"Share Segment"** button.

#### 2. Copy Link

The link includes:
- File ID
- Start time
- End time

**Example:**
```
https://your-domain.com/segment?file=550e8400&start=125.5&end=138.2
```

#### 3. Share

Anyone with access to the system can use this link to jump directly to that segment.

---

## Using the Media Player

### Player Features

The integrated media player supports:


#### Playback Controls

- **Play/Pause**: Space bar or click button
- **Seek**: Click on timeline or use arrow keys
- **Volume**: Adjust with slider or mouse wheel
- **Speed**: 0.5x, 0.75x, 1x, 1.25x, 1.5x, 2x
- **Fullscreen**: For video playback

#### Transcript Sync

The transcript automatically highlights the current segment being played:

- **Auto-scroll**: Transcript follows playback
- **Click to jump**: Click any transcript segment to jump to that time
- **Search in transcript**: Find specific words or phrases

#### Speaker Labels (Audio)

For audio with multiple speakers:
- Each speaker is color-coded
- Speaker labels show who is talking
- Filter by speaker to hear only one person

#### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| Space | Play/Pause |
| ← | Rewind 5 seconds |
| → | Forward 5 seconds |
| ↑ | Volume up |
| ↓ | Volume down |
| F | Fullscreen (video) |
| M | Mute/Unmute |
| 0-9 | Jump to 0%-90% of video |

### Transcript Features

#### Download Transcript

Click **"Download Transcript"** to get:
- **JSON format**: Structured data with timestamps
- **SRT format**: Subtitle file for video players
- **TXT format**: Plain text without timestamps

#### Edit Transcript (if enabled)

Some deployments allow transcript editing:
1. Click **"Edit"** button
2. Make corrections
3. Click **"Save"**
4. System re-indexes with corrected text

#### Search Within Transcript

Use the search box to find specific words or phrases within the transcript:
1. Type your search term
2. Matching segments are highlighted
3. Click to jump to that moment

---

## Best Practices

### For Audio Files

#### Recording Quality

**Optimal Settings:**
- **Format**: WAV or FLAC for best quality, MP3 for smaller files
- **Sample Rate**: 44.1 kHz or 48 kHz
- **Bit Rate**: 128 kbps minimum, 256 kbps recommended
- **Channels**: Mono for single speaker, Stereo for multiple

**Recording Environment:**
- Quiet room with minimal echo
- Close to microphone (6-12 inches)
- Consistent volume levels
- Avoid background music or noise

#### Content Organization

- **Split long recordings**: Break 4+ hour recordings into smaller files
- **Name files descriptively**: "2025-01-27_Interview_Dr_Smith.mp3"
- **Add metadata**: Include speaker names, topics, dates
- **Tag appropriately**: Use consistent tags across related content

### For Video Files

#### Video Quality

**Optimal Settings:**
- **Resolution**: 720p (1280x720) minimum, 1080p (1920x1080) recommended
- **Frame Rate**: 24-30 fps for most content
- **Codec**: H.264 (most compatible)
- **Audio**: AAC codec, 128 kbps minimum

**Recording Tips:**
- Good lighting (avoid backlighting)
- Stable camera (use tripod)
- Clear audio (use external microphone if possible)
- Avoid rapid camera movements

#### Frame Interval Selection

Choose based on content type:

**0.5 seconds (High Detail):**
- Screen recordings with frequent changes
- Demonstrations with detailed steps
- Fast-paced presentations
- Content where every moment matters

**1.0 seconds (Standard):**
- Lectures and presentations
- Interviews
- Webinars
- Most general content

**2.0 seconds (Low Detail):**
- Talking head videos (minimal visual changes)
- Audio podcasts with video
- Static presentations
- Content where audio is primary

**Rule of Thumb:**
- More visual changes = smaller interval
- More static content = larger interval
- When in doubt, use 1.0 seconds

### For Searching

#### Query Formulation

**Good Queries:**
- "How does authentication work in web applications?"
- "Explain the difference between supervised and unsupervised learning"
- "What are the best practices for database design?"

**Poor Queries:**
- "authentication" (too vague)
- "how" (too general)
- "the thing about databases" (unclear)

**Tips:**
- Use complete questions
- Include context
- Be specific about what you're looking for
- Use domain-specific terms when appropriate

#### Using Filters Effectively

**Scenario 1: Looking for a specific video**
- Filter: Video only
- Add date range if you know when it was uploaded
- Use specific terms from the video title

**Scenario 2: Comparing explanations**
- Filter: All modalities
- Look at different sources (text, audio, video)
- Compare relevance scores

**Scenario 3: Finding recent content**
- Use date range filter
- Sort by date (if available)
- Filter by modality if needed

### For Organization

#### Database Structure

**Recommended Approach:**
- Create separate databases for different topics
- Example: "Machine Learning", "Web Development", "Business Meetings"
- Don't mix unrelated content in one database

**Benefits:**
- Faster searches
- Better relevance
- Easier management
- Clearer organization

#### Naming Conventions

**Files:**
```
YYYY-MM-DD_Type_Topic_Speaker.ext
2025-01-27_Lecture_ML_Basics_Dr_Smith.mp4
2025-01-26_Interview_AI_Ethics_Panel.mp3
```

**Databases:**
```
Topic - Subtopic
Machine Learning - Neural Networks
Web Development - Frontend
Business - Q1 2025 Meetings
```

#### Metadata Best Practices

Always include:
- **Title**: Clear, descriptive
- **Date**: When recorded/created
- **Tags**: 3-5 relevant keywords
- **Description**: Brief summary (2-3 sentences)

Optional but helpful:
- Speaker/Presenter name
- Event name
- Location
- Related files

---

## Tips and Tricks

### Speed Up Processing

1. **Use appropriate frame intervals** for videos
   - Don't use 0.5s if 1.0s is sufficient

2. **Compress files before uploading**
   - Use HandBrake for video compression
   - Use Audacity for audio compression

3. **Upload during off-peak hours**
   - Less competition for processing resources

4. **Split very long files**
   - Process 2x 1-hour videos instead of 1x 2-hour video

### Improve Search Accuracy

1. **Add good metadata** when uploading
   - Better metadata = better search results

2. **Use multiple search terms**
   - Try different phrasings
   - Use synonyms

3. **Check all modalities**
   - Don't filter too aggressively
   - Information might be in unexpected places

4. **Review lower-scored results**
   - Sometimes relevant content has lower scores
   - Especially for complex queries

### Save Time

1. **Use keyboard shortcuts** in the media player

2. **Bookmark frequently accessed segments**
   - Save segment links for quick access

3. **Download transcripts** for offline reference

4. **Create playlists** of related segments (if feature available)

### Troubleshooting

#### Upload Fails

**Check:**
- File format is supported
- File size is within limits
- Internet connection is stable
- Sufficient storage space

**Try:**
- Convert to MP4 (video) or MP3 (audio)
- Compress the file
- Upload smaller test file first

#### Processing Takes Too Long

**Normal Processing Times:**
- Audio: ~1/4 of audio duration
- Video: ~1/2 to 1x video duration

**If longer:**
- Check processing status for errors
- System might be under heavy load
- Contact administrator if stuck > 2x expected time

#### Search Returns No Results

**Check:**
- File processing is complete
- You're searching the correct database
- Query is not too specific
- Try broader search terms

**Try:**
- Remove filters
- Use different keywords
- Check if content was actually uploaded

#### Player Won't Load

**Check:**
- Browser is supported
- JavaScript is enabled
- No ad blockers interfering

**Try:**
- Refresh the page
- Clear browser cache
- Try different browser

---

## FAQ

### General Questions

**Q: How long does processing take?**
A: Audio takes about 1/4 of the duration, video takes 1/2 to 1x the duration. A 30-minute video typically processes in 15-30 minutes.

**Q: Can I delete files after uploading?**
A: Yes, but this will remove all associated data (transcripts, embeddings, search results). Deletion is permanent.

**Q: Is my content private?**
A: Content is only accessible to users with access to your database. Check with your administrator about privacy policies.

**Q: Can I edit transcripts?**
A: This depends on your system configuration. Some deployments allow transcript editing, others don't.

**Q: What languages are supported?**
A: The system supports Chinese and English by default. Other languages may be available depending on configuration.

### Upload Questions

**Q: Why was my file rejected?**
A: Common reasons:
- Unsupported format
- File too large
- Corrupted file
- Insufficient storage space

**Q: Can I upload multiple files at once?**
A: Yes, you can select multiple files. They'll be queued and processed sequentially.

**Q: What happens if upload is interrupted?**
A: The system will retry automatically. If it fails completely, you'll need to re-upload.

**Q: Can I cancel processing?**
A: Yes, click the "Cancel" button on the processing status. The file will be marked as failed and you can delete it.

### Search Questions

**Q: Why don't I see my recently uploaded file in search?**
A: The file must complete processing before it appears in search results. Check the processing status.

**Q: How does semantic search work?**
A: The system understands meaning, not just keywords. It finds content related to your query even if exact words don't match.

**Q: Can I search within a specific file?**
A: Yes, go to the file details page and use the "Search in this file" feature.

**Q: Why are results from different modalities ranked differently?**
A: The system normalizes scores across modalities, but text, audio, and video have different characteristics that affect relevance.

### Technical Questions

**Q: What video codecs are supported?**
A: H.264, H.265, VP8, VP9, and most common codecs. If your video doesn't work, try converting to H.264.

**Q: Can I use the API directly?**
A: Yes, see the [API Documentation](API_DOCUMENTATION.md) for details.

**Q: How accurate is the transcription?**
A: Accuracy depends on audio quality, accents, and background noise. Typically 85-95% accurate for clear audio.

**Q: Can I export my data?**
A: Yes, you can download transcripts, export search results, and retrieve original files.

---

## Getting Help

### Resources

- **API Documentation**: [API_DOCUMENTATION.md](API_DOCUMENTATION.md)
- **Deployment Guide**: [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md)
- **System Status**: Check with your administrator

### Support

If you encounter issues:

1. **Check this guide** for solutions
2. **Review error messages** carefully
3. **Try the troubleshooting steps** above
4. **Contact support** with:
   - What you were trying to do
   - Error messages (if any)
   - File details (format, size)
   - Steps to reproduce the issue

### Feedback

We welcome feedback on:
- Feature requests
- Usability improvements
- Bug reports
- Documentation clarity

Contact your system administrator to submit feedback.

---

## Appendix

### Supported Formats Reference

**Audio Formats:**
| Format | Extension | Quality | File Size | Recommended Use |
|--------|-----------|---------|-----------|-----------------|
| MP3 | .mp3 | Good | Small | General use, sharing |
| WAV | .wav | Excellent | Large | High quality, editing |
| M4A | .m4a | Good | Medium | Apple devices |
| FLAC | .flac | Excellent | Large | Archival, lossless |
| OGG | .ogg | Good | Small | Open source projects |
| AAC | .aac | Good | Small | Streaming, mobile |

**Video Formats:**
| Format | Extension | Quality | File Size | Recommended Use |
|--------|-----------|---------|-----------|-----------------|
| MP4 | .mp4 | Excellent | Medium | General use, most compatible |
| AVI | .avi | Good | Large | Legacy content |
| MOV | .mov | Excellent | Large | Apple devices, editing |
| MKV | .mkv | Excellent | Medium | High quality, multiple tracks |
| WEBM | .webm | Good | Small | Web streaming |
| FLV | .flv | Fair | Small | Legacy web content |

### Keyboard Shortcuts Reference

**Media Player:**
| Shortcut | Action |
|----------|--------|
| Space | Play/Pause |
| ← | Rewind 5 seconds |
| → | Forward 5 seconds |
| ↑ | Volume up |
| ↓ | Volume down |
| F | Fullscreen |
| M | Mute/Unmute |
| 0-9 | Jump to position |
| Shift + ← | Rewind 10 seconds |
| Shift + → | Forward 10 seconds |

**Search Interface:**
| Shortcut | Action |
|----------|--------|
| Ctrl/Cmd + K | Focus search box |
| Enter | Execute search |
| Esc | Clear search |
| Tab | Navigate results |

### Glossary

- **ASR**: Automatic Speech Recognition - converts speech to text
- **Embedding**: Vector representation of content for semantic search
- **Frame Interval**: Time between extracted video frames
- **Modality**: Type of content (text, audio, video)
- **Semantic Search**: Search based on meaning, not just keywords
- **Temporal Segment**: Time-bounded portion of audio/video
- **Transcription**: Text version of spoken audio
- **Vector Database**: Database optimized for similarity search

---

**Version**: 1.0.0  
**Last Updated**: January 27, 2025  
**For**: Multimodal Fusion System

---

Thank you for using the Multimodal Fusion System! We hope this guide helps you make the most of the platform's capabilities.
