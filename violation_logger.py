#!/usr/bin/env python3
"""
Violation Logger - Comprehensive logging system for player violations
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
import csv
from logger import get_logger

_log = get_logger("violation_logger")

class ViolationLogger:
    def __init__(self, base_dir=None):
        self.base_dir = Path(base_dir).resolve() if base_dir else Path(__file__).parent.resolve()
        self.violations_dir = self.base_dir / "violations"
        self.log_file = self.violations_dir / "violation_log.json"
        self.csv_file = self.violations_dir / "violation_report.csv"
        
        # Ensure directories exist
        os.makedirs(self.violations_dir, exist_ok=True)
        
        # Initialize log structure
        self.violation_log = self._load_existing_log()
        
        # Initialize CSV headers if file doesn't exist
        self._initialize_csv()
    
    def _load_existing_log(self):
        """Load existing violation log or create new one"""
        if self.log_file.exists():
            try:
                with open(self.log_file, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        
        return {
            "session_info": {
                "created": datetime.now(timezone.utc).isoformat(),
                "total_violations": 0,
                "unique_players": []
            },
            "violations": []
        }
    
    def _initialize_csv(self):
        """Initialize CSV file with headers if it doesn't exist"""
        if not self.csv_file.exists():
            headers = [
                "Violation_ID", "Player_ID", "Timestamp", "Frame_Number",
                "Violation_Count", "Screenshot_Path",
                "Video_Path", "Duration_Seconds", "Boundary_Crossed"
            ]
            
            with open(self.csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
    
    def log_violation(self, player_id, frame_number, screenshot_path=None,
                     video_path=None, boundary_point=None):
        """Log a new violation with comprehensive details"""

        violation_time = datetime.now(timezone.utc)
        violation_id = f"V_{player_id}_{frame_number}_{violation_time.strftime('%Y%m%d_%H%M%S')}"

        # Count previous violations for this player
        player_violation_count = len([v for v in self.violation_log["violations"]
                                    if v["player_id"] == player_id]) + 1

        violation_entry = {
            "violation_id": violation_id,
            "player_id": player_id,
            "timestamp": violation_time.isoformat(),
            "frame_number": frame_number,
            "violation_count_for_player": player_violation_count,
            "screenshot_path": screenshot_path,
            "video_path": video_path,
            "boundary_point": boundary_point,
            "status": "active"
        }
        
        # Add to log
        self.violation_log["violations"].append(violation_entry)
        self.violation_log["session_info"]["total_violations"] += 1
        
        # Convert set to list for JSON serialization, then back to set
        unique_players = set(self.violation_log["session_info"]["unique_players"])
        unique_players.add(player_id)
        self.violation_log["session_info"]["unique_players"] = list(unique_players)
        
        # Save to files
        self._save_log()
        self._append_to_csv(violation_entry)
        
        _log.info(f"Player {int(player_id)} | Violation #{player_violation_count} | Frame {int(frame_number)} | ID: {violation_id}")
        return violation_id
    
    def _save_log(self):
        """Save violation log to JSON file"""
        try:
            with open(self.log_file, 'w') as f:
                json.dump(self.violation_log, f, indent=2, default=str)
        except Exception as e:
            _log.error(f"Failed to save violation log: {e}")
    
    def _append_to_csv(self, violation_entry):
        """Append violation to CSV report"""
        try:
            with open(self.csv_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # Calculate duration if video path exists
                duration = "N/A"
                if violation_entry.get("video_path") and os.path.exists(violation_entry["video_path"]):
                    try:
                        import cv2
                        cap = cv2.VideoCapture(violation_entry["video_path"])
                        fps = cap.get(cv2.CAP_PROP_FPS) or 30
                        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                        duration = f"{frame_count / fps:.2f}" if frame_count > 0 else "N/A"
                        cap.release()
                    except (cv2.error, OSError, ValueError) as e:
                        _log.debug(f"Could not calculate video duration: {e}")
                        duration = "N/A"
                
                # Sanitize string fields to prevent injection in CSV output
                def _safe_str(val):
                    return str(val).replace('\r', '').replace('\n', '') if val is not None else "N/A"

                row = [
                    _safe_str(violation_entry["violation_id"]),
                    _safe_str(violation_entry["player_id"]),
                    _safe_str(violation_entry["timestamp"]),
                    violation_entry["frame_number"],
                    violation_entry["violation_count_for_player"],
                    _safe_str(violation_entry.get("screenshot_path", "N/A")),
                    _safe_str(violation_entry.get("video_path", "N/A")),
                    duration,
                    _safe_str(violation_entry.get("boundary_point", "N/A"))
                ]
                
                writer.writerow(row)
        except Exception as e:
            _log.error(f"Failed to append to CSV: {e}")
    
    def get_violation_summary(self):
        """Get summary of all violations"""
        violations = self.violation_log["violations"]
        
        if not violations:
            return {
                "total_violations": 0,
                "unique_players": 0,
                "player_stats": {},
                "recent_violations": []
            }
        
        # Player statistics
        player_stats = {}
        for violation in violations:
            player_id = violation["player_id"]
            if player_id not in player_stats:
                player_stats[player_id] = {
                    "total_violations": 0,
                    "first_violation": violation["timestamp"],
                    "last_violation": violation["timestamp"]
                }
            
            player_stats[player_id]["total_violations"] += 1
            player_stats[player_id]["last_violation"] = violation["timestamp"]
        
        # Recent violations (last 10)
        recent_violations = sorted(violations, 
                                 key=lambda x: x["timestamp"], 
                                 reverse=True)[:10]
        
        return {
            "total_violations": len(violations),
            "unique_players": len(player_stats),
            "player_stats": player_stats,
            "recent_violations": recent_violations,
            "session_info": self.violation_log["session_info"]
        }
    
    def get_player_violations(self, player_id):
        """Get all violations for a specific player"""
        player_violations = [v for v in self.violation_log["violations"] 
                           if v["player_id"] == player_id]
        
        return sorted(player_violations, key=lambda x: x["timestamp"], reverse=True)
    
    def export_report(self, format_type="json"):
        """Export violation report — saved to logs/ folder"""
        logs_dir = self.base_dir / "logs"
        logs_dir.mkdir(exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        if format_type.lower() == "json":
            export_path = logs_dir / f"violation_report_{timestamp}.json"
            summary = self.get_violation_summary()
            with open(export_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, default=str)

        elif format_type.lower() == "csv":
            export_path = logs_dir / f"violation_summary_{timestamp}.csv"
            summary = self.get_violation_summary()
            with open(export_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["VIOLATION SUMMARY REPORT"])
                writer.writerow(["Generated:", datetime.now(timezone.utc).isoformat()])
                writer.writerow(["Total Violations:", summary["total_violations"]])
                writer.writerow(["Unique Players:", summary["unique_players"]])
                writer.writerow([])
                writer.writerow(["PLAYER STATISTICS"])
                writer.writerow(["Player_ID", "Total_Violations", "First_Violation", "Last_Violation"])
                for player_id, stats in summary["player_stats"].items():
                    writer.writerow([
                        player_id,
                        stats["total_violations"],
                        stats["first_violation"],
                        stats["last_violation"]
                    ])
        else:
            raise ValueError(f"Unsupported format: {format_type}")

        _log.info(f"Report exported to logs/: {export_path}")
        return str(export_path)
    
    def clear_logs(self):
        """Clear all violation logs (use with caution)"""
        self.violation_log = {
            "session_info": {
                "created": datetime.now(timezone.utc).isoformat(),
                "total_violations": 0,
                "unique_players": []
            },
            "violations": []
        }
        self._save_log()
        # Force CSV recreation with headers
        if self.csv_file.exists():
            self.csv_file.unlink()
        self._initialize_csv()
        _log.info("All violation logs cleared")

class _ViolationLoggerRegistry:
    """Encapsulates the singleton violation logger to avoid mutable global state."""
    _instance = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = ViolationLogger()
        return cls._instance


def get_violation_logger():
    """Get global violation logger instance"""
    return _ViolationLoggerRegistry.get()

def log_violation(player_id, frame_number, screenshot_path=None, video_path=None,
                 boundary_point=None):
    """Convenience function to log a violation"""
    logger = get_violation_logger()
    return logger.log_violation(player_id, frame_number, screenshot_path,
                              video_path, boundary_point)

if __name__ == "__main__":
    # Test the violation logger
    logger = ViolationLogger()
    
    # Test logging some violations
    logger.log_violation(1, 150, "screenshot1.jpg", "video1.mp4")
    logger.log_violation(2, 200, "screenshot2.jpg", "video2.mp4")
    logger.log_violation(1, 300, "screenshot3.jpg", "video3.mp4")
    
    # Print summary
    summary = logger.get_violation_summary()
    print("\nViolation Summary:")
    print(f"Total Violations: {summary['total_violations']}")
    print(f"Unique Players: {summary['unique_players']}")
    
    for player_id, stats in summary['player_stats'].items():
        print(f"Player {player_id}: {stats['total_violations']} violations")
    
    # Export report
    logger.export_report("json")
    logger.export_report("csv")