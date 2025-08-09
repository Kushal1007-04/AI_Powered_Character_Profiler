from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional

import cv2
import numpy as np
import io
from PIL import Image
import colorgram
import base64
import random
import asyncio
import requests
from io import BytesIO

from dotenv import load_dotenv
import os

# Explicitly give the full path to your .env
dotenv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv(dotenv_path=dotenv_path)




# === CONFIGURE YOUR API KEY HERE ===
API_KEY = os.getenv("REACT_APP_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID_MALE = os.getenv("ELEVENLABS_VOICE_ID_MALE")      
ELEVENLABS_VOICE_ID_FEMALE =  os.getenv("ELEVENLABS_VOICE_ID_FEMALE")

app = FastAPI(title="Character Persona Profiler API")

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load OpenCV face cascade
try:
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        raise Exception("Haarcascade file not loaded properly")
except Exception as e:
    print(f"Error loading cascade: {str(e)}")

# Response models
class TraitProfile(BaseModel):
    speech_style: str
    walking_style: str
    fashion_style: str
    traits: List[str]
    voice_sample: Optional[str] = None
    gender: Optional[str] = None

class ProfileResponse(BaseModel):
    profile: TraitProfile
    processed_image: str  # Base64 image

class TextToSpeechRequest(BaseModel):
    text: str
    gender: str  # "male" or "female"
    emotion: Optional[str] = "neutral"  # Can be "happy", "sad", etc.

# === Secure endpoint ===
@app.post("/generate-voice/")
async def generate_voice(request: TextToSpeechRequest):
    try:
        voice_id = (
            ELEVENLABS_VOICE_ID_FEMALE 
            if request.gender == "female" 
            else ELEVENLABS_VOICE_ID_MALE
        )
        
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        
        headers = {
            "xi-api-key": ELEVENLABS_API_KEY,
            "Content-Type": "application/json"
        }
        
        data = {
            "text": request.text,
            "voice_settings": {
                "stability": 0.7,
                "similarity_boost": 0.8
            }
        }
        
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        
        # Return the audio data as base64
        audio_bytes = BytesIO(response.content)
        audio_base64 = base64.b64encode(audio_bytes.getvalue()).decode('utf-8')
        
        return {"audio": f"data:audio/mpeg;base64,{audio_base64}"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/analyze-character/", response_model=ProfileResponse)
async def analyze_character(file: UploadFile = File(...), x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing API key")

    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    try:
        print("Starting image processing")  # Debug log
        contents = await file.read()
        print(f"Received {len(contents)} bytes")  # Debug log
        
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(400, "Could not decode image")
        
        print(f"Image shape: {img.shape}")  # Debug image dimensions
        
        # New face analysis step
        face_features = analyze_face_opencv(img)
        print(f"Face features: {face_features}")  # Debug face detection
        
        # Continue with the existing processing
        profile = process_character_image(img)
        annotated_img = annotate_image(img)
        
        _, encoded_img = cv2.imencode('.png', annotated_img)
        encoded_img_str = base64.b64encode(encoded_img).decode('utf-8')
        
        return ProfileResponse(
            profile=profile,
            processed_image=f"data:image/png;base64,{encoded_img_str}"
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"Full error details: {e.__class__.__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(500, "Image processing failed")


def process_character_image(img):
    """Process the character image with validation"""
    if img is None or img.size == 0:
        raise ValueError("Invalid image provided for processing")
    
    try:
        if len(img.shape) != 3 or img.shape[2] != 3:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        # 1. Pose analysis
        pose_features = analyze_pose_simple(img)
        print("Pose features:", pose_features)
        
        # 2. Face Analysis
        face_features = analyze_face_opencv(img)
        print("Face features:", face_features)
        
        # 3. Color Analysis
        color_features = analyze_colors(img)
        print("Color features:", color_features)
        
        # 4. Generate profile - PASS THE IMAGE HERE
        profile = generate_profile(img, pose_features, face_features, color_features)
        return profile
        
    except Exception as e:
        print(f"Error in process_character_image: {str(e)}")
        raise

def analyze_pose_simple(img):
    """
    Simple pose analysis using image segmentation and color distribution
    """
    height, width = img.shape[:2]
    features = {}
    
    # Analyze vertical distribution of colors
    # Divide the image into upper and lower halves
    upper_half = img[0:height//2, :]
    lower_half = img[height//2:, :]
    
    # Calculate average colors in each segment
    upper_avg_color = np.mean(upper_half, axis=(0, 1))
    lower_avg_color = np.mean(lower_half, axis=(0, 1))
    
    # Calculate color difference between upper and lower parts
    color_diff = np.sum(np.abs(upper_avg_color - lower_avg_color))
    
    # Determine posture based on color distribution
    # If there's significant difference, likely to have a defined stance
    features["posture"] = "upright" if color_diff > 50 else "relaxed"
    
    # Analyze horizontal distribution for stance
    left_half = img[:, 0:width//2]
    right_half = img[:, width//2:]
    
    left_avg_color = np.mean(left_half, axis=(0, 1))
    right_avg_color = np.mean(right_half, axis=(0, 1))
    
    horizontal_diff = np.sum(np.abs(left_avg_color - right_avg_color))
    
    # Determine stance based on horizontal symmetry
    features["stance"] = "wide" if horizontal_diff < 30 else "narrow"
    
    return features

def analyze_face_opencv(img):
    """Extract facial features using OpenCV's face detection"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    
    # Initialize with default values
    features = {
        "face_detected": False,
        "expression": "unknown",
        "face_rect": (0, 0, 0, 0)
    }
    
    if len(faces) > 0:
        try:
            # Convert numpy array to tuple and ensure 4 values
            face = faces[0]  # Take first face found
            features["face_rect"] = (
                int(face[0]),  # x
                int(face[1]),  # y 
                int(face[2]),  # width
                int(face[3])   # height
            )
            features["face_detected"] = True
            
            # Expression analysis
            x, y, w, h = features["face_rect"]
            face_roi = gray[y:y+h, x:x+w]
            edges = cv2.Canny(face_roi, 100, 200)
            edge_density = np.sum(edges > 0) / (w * h)
            features["expression"] = "expressive" if edge_density > 0.1 else "neutral"
            
        except Exception as e:
            print(f"Face processing error: {str(e)}")
            features["face_detected"] = False
    
    return features

def analyze_colors(img):
    """Extract color palette features using colorgram"""
    # Convert to PIL Image for colorgram
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    # Extract top colors
    colors = colorgram.extract(pil_img, 5)
    
    # Analyze color scheme
    features = {
        "palette": [
            {"r": c.rgb.r, "g": c.rgb.g, "b": c.rgb.b, "proportion": c.proportion} 
            for c in colors
        ]
    }
    
    # Determine dominant color category
    main_color = colors[0].rgb
    r, g, b = main_color.r, main_color.g, main_color.b
    
    # Simple color categorization
    if max(r, g, b) < 100:
        features["color_mood"] = "dark"
    elif min(r, g, b) > 200:
        features["color_mood"] = "light"
    elif r > max(g, b) + 50:
        features["color_mood"] = "warm"
    elif b > max(r, g) + 50:
        features["color_mood"] = "cool"
    else:
        features["color_mood"] = "balanced"
        
    return features

def determine_gender(img, face_features, color_features):
    """Enhanced gender detection with multiple visual cues"""
    gender_score = 0
    
    # 1. Face analysis (if face detected)
    if face_features.get("face_detected", False):
        try:
            x, y, w, h = face_features["face_rect"]
            
            # Only proceed if we have valid dimensions
            if w > 0 and h > 0:
                # Face aspect ratio
                aspect_ratio = w / h
                gender_score += 1 if aspect_ratio > 0.85 else -1
                
                # Facial hair detection
                if y + h < img.shape[0] and x + w < img.shape[1]:
                    lower_face = img[y+int(h*0.6):y+h, x:x+w]
                    if lower_face.size > 0:
                        gray_lower = cv2.cvtColor(lower_face, cv2.COLOR_BGR2GRAY)
                        _, beard_mask = cv2.threshold(gray_lower, 50, 255, cv2.THRESH_BINARY_INV)
                        beard_area = np.sum(beard_mask) / 255
                        if beard_area > (w * 0.1):
                            gender_score += 2
        except Exception as e:
            print(f"Gender face analysis skipped: {str(e)}")
        
    # 2. Color analysis (unchanged)
    color_mood = color_features.get("color_mood", "balanced")
    if color_mood in ["light", "warm"]:
        gender_score -= 1
    elif color_mood in ["dark", "cool"]:
        gender_score += 1
    
    # 3. Hair length estimation (with bounds checking)
    if face_features.get("face_detected", False):
        x, y, w, _ = face_features.get("face_rect", (0, 0, img.shape[1], img.shape[0]))
        if y > 0 and w > 0:  # Ensure valid face position
            edges = cv2.Canny(img, 100, 200)
            hair_region = edges[max(0, y-50):y, x:x+w]  # Area above face
            if hair_region.size > 0:
                hair_density = np.sum(hair_region > 0) / (w * min(y, 50))
                if hair_density > 0.2:
                    gender_score -= 1.5
    
    return "female" if gender_score < 0 else "male"

def generate_profile(img, pose_features, face_features, color_features):
    """Generate character profile with enhanced gender detection"""
    
    # Determine gender
    gender = determine_gender(img, face_features, color_features)
    
    # Generate profile with gender context
    profile = TraitProfile(
        speech_style=generate_speech_style(pose_features, face_features, color_features, gender),
        walking_style=generate_walking_style(pose_features, gender),
        fashion_style=generate_fashion_style(color_features, gender),
        traits=generate_traits(pose_features, face_features, color_features, gender),
        gender=gender
    )
    
    return profile

def should_include_negative_traits(face_features, color_features):
    """Determine if negative traits should be included based on image analysis"""
    # If no face is detected, higher chance of negative traits (mysterious/unknown)
    if not face_features.get("face_detected", False):
        return random.random() < 0.9  # 60% chance
    
    # Dark color mood increases chance of negative traits
    if color_features.get("color_mood") == "dark":
        return random.random() < 0.5  # 50% chance
    
    # For expressive faces, check edge density
    if face_features.get("expression") == "expressive":
        # More edges might mean more extreme expressions (positive or negative)
        return random.random() < 0.4  # 40% chance
    
    # Default chance
    return random.random() < 0.3  # 30% chance for neutral cases

import random

def generate_speech_style(pose_features, face_features, color_features, gender):
    """Generate speech style with gender context and possible negative traits"""
    posture = pose_features.get("posture", "relaxed")
    color_mood = color_features.get("color_mood", "balanced")
    include_negative = should_include_negative_traits(face_features, color_features)

    base_styles = {
        "upright": {
            "female": {
                "dark": {
                    "positive": [
                        "Speaks with a commanding yet elegant tone, full of confidence",
                        "Projects a cool, composed voice with graceful articulation"
                    ],
                    "negative": [
                        "Uses a cold, dismissive tone that can feel condescending",
                        "Talks in a rigid, controlling manner, lacking empathy"
                    ]
                },
                "light": {
                    "positive": [
                        "Talks with a cheerful, melodic inflection, full of energy",
                        "Uses a clear, uplifting tone that radiates positivity"
                    ],
                    "negative": [
                        "Speaks too quickly, sometimes lacking seriousness",
                        "Can come off as overly bubbly or superficial"
                    ]
                },
                "warm": {
                    "positive": [
                        "Speaks passionately, often using expressive language",
                        "Talks with emotional warmth, creating a personal connection"
                    ],
                    "negative": [
                        "Can sound overly dramatic or emotionally intense",
                        "May overwhelm others with excessive expressiveness"
                    ]
                },
                "cool": {
                    "positive": [
                        "Maintains a calm, refined tone with thoughtful phrasing",
                        "Speaks with a poised, mentor-like voice with gentle cadence"
                    ],
                    "negative": [
                        "May come off as detached or overly analytical",
                        "Speaks with little emotion, which can feel impersonal"
                    ]
                },
                "balanced": {
                    "positive": [
                        "Speaks in a well-paced, articulate tone with warmth",
                        "Combines clarity and empathy in their speech patterns"
                    ],
                    "negative": [
                        "Can appear calculated or overly rehearsed",
                        "Sometimes sounds too neutral, lacking enthusiasm"
                    ]
                }
            },
            "male": {
                "dark": {
                    "positive": [
                        "Speaks with a deep, authoritative voice, full of presence",
                        "Projects a strong, commanding tone with deliberate pacing"
                    ],
                    "negative": [
                        "Comes off as intimidating or aggressive",
                        "Uses a stern tone that may alienate listeners"
                    ]
                },
                "light": {
                    "positive": [
                        "Talks energetically with a resonant, friendly tone",
                        "Speaks with bright, encouraging inflections"
                    ],
                    "negative": [
                        "Can sound overly excitable or ungrounded",
                        "May interrupt or dominate conversations with energy"
                    ]
                },
                "warm": {
                    "positive": [
                        "Speaks passionately, often gesturing with strong words",
                        "Talks with emotional intensity, making a powerful impact"
                    ],
                    "negative": [
                        "Can become overly intense or confrontational",
                        "Sometimes lacks balance in emotional delivery"
                    ]
                },
                "cool": {
                    "positive": [
                        "Maintains a steady, rational tone with measured words",
                        "Speaks with a composed, mentor-like voice with soft cadence"
                    ],
                    "negative": [
                        "Comes across as emotionally distant",
                        "Tone can seem overly serious or monotonous"
                    ]
                },
                "balanced": {
                    "positive": [
                        "Speaks in a well-paced, articulate tone with warmth",
                        "Combines clarity and empathy in their speech patterns"
                    ],
                    "negative": [
                        "Sometimes appears rehearsed or lacking spontaneity",
                        "May be too balanced, making speech forgettable"
                    ]
                }
            }
        },
        "relaxed": {
            "female": {
                "dark": {
                    "positive": [
                        "Speaks softly but leaves a lasting impression",
                        "Drawls casually with a mysterious, charming edge"
                    ],
                    "negative": [
                        "Can sound disengaged or disinterested",
                        "Might come across as aloof or too casual"
                    ]
                },
                "light": {
                    "positive": [
                        "Chatters freely with a bubbly, spontaneous tone",
                        "Laughs often while speaking in a vibrant, melodic rhythm"
                    ],
                    "negative": [
                        "Can be overly chatty or lack focus",
                        "May not be taken seriously due to playfulness"
                    ]
                },
                "warm": {
                    "positive": [
                        "Talks warmly, often using familiar words and gestures",
                        "Speaks like an old friend — inviting and expressive"
                    ],
                    "negative": [
                        "Might be too informal or overly sentimental",
                        "Can appear unprofessional in formal settings"
                    ]
                },
                "cool": {
                    "positive": [
                        "Speaks slowly and calmly with subtle humor",
                        "Has a relaxed delivery with thoughtful pauses"
                    ],
                    "negative": [
                        "May seem disinterested or unmotivated",
                        "Could lack impact due to low energy"
                    ]
                },
                "balanced": {
                    "positive": [
                        "Uses an easy-going tone with occasional bursts of energy",
                        "Talks naturally, flowing between ideas with grace"
                    ],
                    "negative": [
                        "May ramble or lack structure in speech",
                        "Can appear indecisive or vague"
                    ]
                }
            },
            "male": {
                "dark": {
                    "positive": [
                        "Speaks in a deep, thoughtful tone with a hint of mystery",
                        "Drawls casually with a laid-back but impactful style"
                    ],
                    "negative": [
                        "Can sound indifferent or brooding",
                        "May come off as disinterested or too casual"
                    ]
                },
                "light": {
                    "positive": [
                        "Talks freely with a spontaneous, cheerful tone",
                        "Laughs often while speaking in a lively, upbeat rhythm"
                    ],
                    "negative": [
                        "Can be perceived as immature or unfocused",
                        "May lack authority or gravity"
                    ]
                },
                "warm": {
                    "positive": [
                        "Speaks warmly with a reassuring, friendly tone",
                        "Talks like an old friend, making people feel at ease"
                    ],
                    "negative": [
                        "Might overuse casual terms or humor",
                        "Can be too informal for serious discussions"
                    ]
                },
                "cool": {
                    "positive": [
                        "Speaks slowly and calmly, with a hint of dry humor",
                        "Has a relaxed, confident delivery with thoughtful pauses"
                    ],
                    "negative": [
                        "Can sound bored or uninvested",
                        "May struggle to engage listeners"
                    ]
                },
                "balanced": {
                    "positive": [
                        "Uses a relaxed, conversational tone with a steady rhythm",
                        "Speaks naturally, smoothly transitioning between topics"
                    ],
                    "negative": [
                        "Sometimes lacks enthusiasm or dynamism",
                        "Speech may feel too casual for formal settings"
                    ]
                }
            }
        }
    }

    style_data = base_styles[posture][gender][color_mood]
    if include_negative:
        return random.choice(style_data["positive"] + style_data["negative"])
    return random.choice(style_data["positive"])

import random

def generate_walking_style(pose_features,gender):
    """Generate walking style description with both positive and negative options"""
    stance = pose_features.get("stance", "narrow")
    posture = pose_features.get("posture", "relaxed")
    include_negative = random.random() < 0.3  # 30% chance for negative

    options = {
        ("wide", "upright"): {
            "positive": [
                "Walks with confident strides, owning the space",
                "Moves boldly with powerful steps and upright posture",
                "Struts with purpose and strength in every movement"
            ],
            "negative": [
                "Stomps around arrogantly, demanding attention",
                "Moves with aggressive, overbearing steps",
                "Marches in a way that feels intimidating rather than graceful"
            ]
        },
        ("narrow", "upright"): {
            "positive": [
                "Walks with poise and precision, every step calculated",
                "Moves with deliberate grace and high posture",
                "Steps confidently, but conservatively — always composed"
            ],
            "negative": [
                "Appears stiff and overly self-conscious while walking",
                "Takes rigid steps that lack natural flow",
                "Moves with a tension that suggests discomfort"
            ]
        },
        ("wide", "relaxed"): {
            "positive": [
                "Saunters casually, arms loose and vibe chill",
                "Walks with a bouncy, carefree rhythm",
                "Moves like they're strolling through a music video"
            ],
            "negative": [
                "Slouches while walking, seeming uninterested",
                "Drags feet with exaggerated laziness",
                "Moves with sloppy, careless motions"
            ]
        },
        ("narrow", "relaxed"): {
            "positive": [
                "Glides softly with minimal effort, quietly present",
                "Shuffles lightly with relaxed shoulders and easy pace",
                "Wanders with gentle, nonchalant steps"
            ],
            "negative": [
                "Shuffles awkwardly, lacking direction or energy",
                "Moves timidly, barely making an impression",
                "Walks with uncertain, hesitant steps"
            ]
        }
    }

    style_options = options.get((stance, posture), {
        "positive": ["Moves with a distinctive rhythm that reflects their unique style"],
        "negative": ["Shambles about awkwardly, lacking coordination"]
    })

    if include_negative:
        return random.choice(style_options["negative"] + style_options["positive"])
    return random.choice(style_options["positive"])


def generate_fashion_style(color_features, gender):
    """Generate fashion style description with subtle variation"""

    color_mood = color_features.get("color_mood", "balanced")

    fashion_styles = {
        "dark": [
            "Wears sleek, mysterious attire in dark tones and minimal accessories",
            "Prefers gothic aesthetics with structured layers and statement pieces",
            "Opt for dark ensembles that convey power and sophistication"
        ],
        "light": [
            "Favors bright, cheerful clothing with playful patterns",
            "Enjoys pastel tones, airy fabrics, and light accessories",
            "Wears vibrant styles that reflect optimism and energy"
        ],
        "warm": [
            "Dresses in rich, warm colors with inviting textures",
            "Prefers bold prints, natural fabrics, and layered outfits",
            "Exudes creative energy through warm, earthy tones"
        ],
        "cool": [
            "Chooses sleek silhouettes in cool tones with modern accents",
            "Prefers minimalist aesthetics with icy palettes and structure",
            "Favors clean, contemporary outfits in calm colors"
        ],
        "balanced": [
            "Blends styles harmoniously with color-coordinated outfits",
            "Curates a versatile wardrobe with symmetry and poise",
            "Combines elements of formal and casual in a balanced fashion"
        ]
    }

    return random.choice(fashion_styles[color_mood])

import random

def generate_traits(pose_features, face_features, color_features, gender):
    """Generate personality traits with both positive and negative options"""

    traits = []

    # Traits based on posture
    posture_traits = {
        "upright": {
            "positive": ["disciplined", "confident", "formal", "ambitious", "assertive"],
            "negative": ["rigid", "domineering", "stiff", "authoritarian", "inflexible"]
        },
        "relaxed": {
            "positive": ["easy-going", "approachable", "casual", "friendly", "laid-back"],
            "negative": ["lazy", "undisciplined", "apathetic", "sluggish", "careless"]
        }
    }
    posture = pose_features.get("posture", "relaxed")
    include_negative = should_include_negative_traits(face_features, color_features)

    if include_negative:
        traits += random.sample(posture_traits[posture]["positive"], 1)
        traits += random.sample(posture_traits[posture]["negative"], 1)
    else:
        traits += random.sample(posture_traits[posture]["positive"], 2)

    # Traits based on facial expression
    expression_traits = {
        "expressive": {
            "positive": ["emotional", "animated", "outgoing", "dramatic"],
            "negative": ["volatile", "temperamental", "hysterical", "unpredictable"]
        },
        "neutral": {
            "positive": ["reserved", "thoughtful", "composed", "serious"],
            "negative": ["cold", "distant", "unfeeling", "aloof"]
        },
        "unknown": {
            "positive": ["mysterious", "enigmatic", "secretive"],
            "negative": ["deceptive", "untrustworthy", "sinister"]
        }
    }
    expression = face_features.get("expression", "unknown")
    if include_negative:
        traits += random.sample(expression_traits[expression]["negative"], 1)
    else:
        traits += random.sample(expression_traits[expression]["positive"], 1)

    # Traits based on color mood
    color_traits = {
        "dark": {
            "positive": ["intense", "mysterious", "sophisticated", "brooding"],
            "negative": ["gloomy", "depressive", "cynical", "menacing"]
        },
        "light": {
            "positive": ["energetic", "optimistic", "playful", "bubbly"],
            "negative": ["naive", "frivolous", "superficial", "childish"]
        },
        "warm": {
            "positive": ["passionate", "emotional", "creative", "fiery"],
            "negative": ["hot-headed", "impulsive", "melodramatic", "volatile"]
        },
        "cool": {
            "positive": ["calm", "logical", "wise", "collected"],
            "negative": ["detached", "unemotional", "calculating", "indifferent"]
        },
        "balanced": {
            "positive": ["harmonious", "well-rounded", "diplomatic", "versatile"],
            "negative": ["indecisive", "wishy-washy", "unremarkable", "mediocre"]
        }
    }
    color_mood = color_features.get("color_mood", "balanced")
    if include_negative:
        traits += random.sample(color_traits[color_mood]["negative"], 1)
    else:
        traits += random.sample(color_traits[color_mood]["positive"], 1)

    # Shuffle and limit to 4 traits
    random.shuffle(traits)
    return traits[:4]


def annotate_image(img):
    """Create an annotated version of the image for visualization"""
    # Create a copy to avoid modifying the original
    annotated = img.copy()
    
    # Draw detected faces
    gray = cv2.cvtColor(annotated, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    
    for (x, y, w, h) in faces:
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (255, 0, 0), 2)
    
    # Draw basic body regions for pose visualization
    height, width = annotated.shape[:2]
    
    # Draw horizontal divider
    cv2.line(annotated, (0, height//2), (width, height//2), (0, 255, 0), 2)
    # Draw vertical divider
    cv2.line(annotated, (width//2, 0), (width//2, height), (0, 255, 0), 2)
    
    # Add color palette visualization
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    colors = colorgram.extract(pil_img, 5)
    
    # Draw color palette boxes
    box_height = 50
    box_width = width // len(colors)
    
    for i, color in enumerate(colors):
        r, g, b = color.rgb.r, color.rgb.g, color.rgb.b
        start_x = i * box_width
        end_x = (i + 1) * box_width
        cv2.rectangle(
            annotated, 
            (start_x, height - box_height), 
            (end_x, height), 
            (b, g, r),  # OpenCV uses BGR
            -1  # Fill
        )
    
    return annotated


import openai
from openai import OpenAI
from pydantic import BaseModel
from typing import List, Optional

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)


class ChatRequest(BaseModel):
    profile: TraitProfile
    message: str

@app.post("/chat-character/")
async def chat_with_character(req: ChatRequest):
    prompt = build_character_prompt(req.profile.dict())
    try:
        # Existing chat generation code
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": req.message}
            ]
        )
        reply = response.choices[0].message.content
        
        # Determine gender from traits/fashion style
        traits = " ".join(req.profile.traits).lower()
        fashion = req.profile.fashion_style.lower()
        is_female = ("playful" in traits or 
                    "dress" in fashion or 
                    "soft" in fashion or 
                    "pastel" in fashion)
        
        # Generate voice
        voice_response = await generate_voice(TextToSpeechRequest(
            text=reply,
            gender="female" if is_female else "male"
        ))
        
        return {
            "reply": reply,
            "voice_sample": voice_response["audio"]
        }
        
    except Exception as e:
        print("❌ Error:", str(e))
        raise HTTPException(status_code=500, detail=str(e))

def build_character_prompt(profile):
    traits = ", ".join(profile.get("traits", []))
    speech = profile.get("speech_style")
    walk = profile.get("walking_style")
    fashion = profile.get("fashion_style")

    return f"""
You are no longer an AI assistant. You are now a fictional character.

Speak, think, and respond as if you are this person. Do not mention that you are AI.

Here is your detailed personality:

- Speech Style: {speech}
- Walking Style: {walk}
- Fashion Style: {fashion}
- Traits: {traits}

Rules you must follow:
- Always reply in a way that reflects this character's personality.
- Use matching tone, vocabulary, emotion, and quirks.
- Stay in character — never break, never explain you're AI.
- Your replies can be witty, dramatic, formal, cheerful, sarcastic — as your personality dictates.

Start responding to the human as if you ARE this character now.
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)