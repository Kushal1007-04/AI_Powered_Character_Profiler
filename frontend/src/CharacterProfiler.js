import React, { useState } from 'react';
import './App.css';

function CharacterProfiler() {
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const sampleLine = result?.profile
  ? `Hi! I'm a ${result.profile.traits.join(", ")} character who speaks like this.`
  : "This is how the character might speak.";
  const [error, setError] = useState(null);


  const handleImageChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setImage(file);
      setPreview(URL.createObjectURL(file));
      setResult(null); // Clear previous results
      setError(null);  // Clear previous errors
    }
  };

  const analyzeCharacter = async () => {
    if (!image) {
      setError("Please select an image first");
      return;
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', image);

    try {
      console.log("API Key from env:", process.env.REACT_APP_API_KEY);
      const response = await fetch('http://localhost:8000/analyze-character/', {
        method: 'POST',
        headers: {
          'x-api-key': process.env.REACT_APP_API_KEY
        },
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json(); // Try to get error details
        throw new Error(errorData.detail || `Server error: ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
      setChatHistory([]);
    
    } catch (err) {
      console.error('Full error:', err);
      setError(`Error: ${err.message}`);
      // Show more details in console for debugging
      if (err.response) {
        console.error('Response error:', await err.response.json());
      }
    } finally {
      setLoading(false);
    }
  };
  

  const [chatInput, setChatInput] = useState("");
  const [chatHistory, setChatHistory] = useState([]);

  const sendMessage = async () => {
    if (!chatInput.trim() || !result) return;
  
    const newMessage = { sender: "user", text: chatInput };
    setChatHistory([...chatHistory, newMessage]);
    setChatInput("");
  
    try {
      console.log("API Key from env:", process.env.REACT_APP_API_KEY);
      const response = await fetch("http://localhost:8000/chat-character/", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-api-key": process.env.REACT_APP_API_KEY
        },
        body: JSON.stringify({
          profile: result.profile,
          message: chatInput
        }),
      });
  
      const data = await response.json();
      const replyMessage = { sender: "character", text: data.reply };
      setChatHistory((prev) => [...prev, replyMessage]);
  
      if (data.voice_sample && voiceEnabled) {
        const audio = new Audio(data.voice_sample);
        audio.play();
      }
    } catch (err) {
      console.error(err);
      setChatHistory((prev) => [...prev, { sender: "system", text: "Error getting reply" }]);
    }
  };

  const speakText = async (text, profile) => {
    if (!voiceEnabled) return;

    try {
      // Determine gender from traits/fashion style
      const traits = profile?.traits?.join(" ").toLowerCase() || "";
      const fashion = profile?.fashion_style?.toLowerCase() || "";
      const isFemale = traits.includes("playful") || 
                      fashion.includes("dress") || 
                      fashion.includes("soft") || 
                      fashion.includes("pastel");

      // Call backend to generate voice
      console.log("API Key from env:", process.env.REACT_APP_API_KEY);
      const response = await fetch("http://localhost:8000/generate-voice/", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-api-key": process.env.REACT_APP_API_KEY// Same as other endpoints
        },
        body: JSON.stringify({
          text: text,
          gender: profile.gender || "female"
        })
      });

      const data = await response.json();
    
      // Create audio element and play
      const audio = new Audio(data.audio);
      audio.play();
    
    } catch (err) {
      console.error("Voice generation failed:", err);
    }
  };

  const getPreferredVoice = (gender = "male") => {
    const voices = window.speechSynthesis.getVoices();
  
    if (!voices.length) return null;
  
    const femaleVoice = voices.find((v) =>
      /female|woman|zira|susan|emma|samantha/i.test(v.name)
    );
    const maleVoice = voices.find((v) =>
      /male|man|david|alex|fred|daniel/i.test(v.name)
    );
  
    return gender === "female" ? femaleVoice || voices[0] : maleVoice || voices[0];
  };

  const [videoUrl, setVideoUrl] = useState(null);

  const handleGenerateVideo = async () => {
    const script = `Hello! I walk ${result.profile.walking_style.toLowerCase()}, dress ${result.profile.fashion_style.toLowerCase()}, and speak like this.`;
    const imageUrl = prompt("Paste a public image URL of the character (hosted on imgbb/imgur/etc):");

    const response = await fetch("http://localhost:8000/generate-video/", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ text: script, image_url: imageUrl })
    });

    const data = await response.json();
    setVideoUrl(data.video_url);
  };

  

  return (
    <div className="app-container">
      <header>
        <h1>Character Persona Profiler</h1>
        <p>Upload an image of a fictional character to generate a personality profile</p>
      </header>

      <div className="main-content">
        <div className="upload-section">
          <div className="image-upload">
            <label htmlFor="upload" className="upload-label">
              {preview ? (
                <img src={preview} alt="Preview" className="image-preview" />
              ) : (
                <div className="upload-prompt">
                  <span>Upload Character Image</span>
                  <small>Click or drag an image here</small>
                </div>
              )}
            </label>
            <input
              type="file"
              id="upload"
              accept="image/*"
              onChange={handleImageChange}
              className="file-input"
            />
          </div>
          <button 
            onClick={analyzeCharacter} 
            disabled={!image || loading}
            className="analyze-button"
          >
            {loading ? 'Analyzing...' : 'Analyze Character'}
          </button>
        </div>

        {error && <div className="error-message">{error}</div>}

        {result && (
          <div className="results-section">
            <h2>Character Profile</h2>
            
            <div className="profile-grid">
              <div className="profile-image">
                <img 
                  src={result.processed_image} 
                  alt="Analyzed Character" 
                  className="analyzed-image" 
                />
              </div>
              
              <div className="profile-details">
                <div className="profile-item">
                  <h3>Speech Style</h3>
                  <p>{result.profile.speech_style}</p>
                </div>
                
                <div className="profile-item">
                  <h3>Walking Style</h3>
                  <p>{result.profile.walking_style}</p>
                </div>
                
                <div className="profile-item">
                  <h3>Fashion Style</h3>
                  <p>{result.profile.fashion_style}</p>
                </div>
                
                <div className="profile-item">
                  <h3>Personality Traits</h3>
                  <div className="traits-list">
                    {result.profile.traits.map((trait, index) => (
                      <span key={index} className="trait-tag">{trait}</span>
                    ))}
                  </div>
                </div>
                
                {result.profile.voice_sample && (
                  <div className="profile-item">
                    <h3>Voice Sample</h3>
                    <audio controls src={result.profile.voice_sample} />
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {result && (
          <div className="voice-preview-section">
            <h3>🎤 Character Voice Preview</h3>
            <p>This is the tone in which this character might speak:</p>
            <button
              onClick={() => speakText(sampleLine, result.profile)}
              className="voice-sample-button"
            >
              ▶️ Play Voice Sample
            </button>
            {result.profile.voice_sample && (
              <audio controls src={result.profile.voice_sample} />
            )}
          </div>
        )}

        {result && (
          <div className="chat-section">
            <h2>Chat with the Character</h2>

            <button
              onClick={() => setVoiceEnabled(!voiceEnabled)}
              style={{ marginBottom: "1rem", padding: "0.5rem 1rem" }}
            >
              {voiceEnabled ? "🔇 Mute Voice" : "🔊 Enable Voice"}
            </button>
            <div className="chat-box">
              {chatHistory.map((msg, index) => (
                <div
                  key={index}
                  className={`chat-bubble ${msg.sender === "user" ? "user-bubble" : "character-bubble"}`}
                >
                  <strong>{msg.sender === "user" ? "You" : "Character"}:</strong> {msg.text}
                </div>
              ))}
            </div>
            <div className="chat-input">
              <input
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Type your message..."
              />
              <button onClick={sendMessage}>Send</button>
            </div>
          </div>
        )}

        {result && (
          <div style={{ marginBottom: "1rem" }}>
            <h3>🎬 Generate Talking Character Video</h3>
            <button onClick={handleGenerateVideo}>🎥 Create Video</button>
          </div>
        )}

        {videoUrl && (
          <div className="video-preview">
            <video controls width="300" src={videoUrl}></video>
          </div>
        )}

        
      </div>

      <footer>
        <p>Character Persona Profiler • Image Analysis + ML-Generated Profiles</p>
      </footer>
    </div>
  );
}


export default CharacterProfiler;

