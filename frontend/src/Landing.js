import React from "react";
import "./Landing.css";

const Landing = ({ onStart }) => {
  return (
    <div className="landing-container">
      <div className="landing-content">
        <h1>Character Persona Profiler</h1>
        <p>Upload a character image. Get their personality. Talk to them.</p>
        <button className="start-button" onClick={onStart}>
          Start Profiling
        </button>
      </div>
    </div>
  );
};

export default Landing;
