#!/usr/bin/env python3
"""
Violation Viewer - GUI component for viewing violation logs and reports
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import json
import csv
from datetime import datetime, timezone
from pathlib import Path
import os
from violation_logger import get_violation_logger

class ViolationViewer:
    def __init__(self, parent_frame, violation_logger=None, on_exit_callback=None):
        self.parent_frame = parent_frame
        self.violation_logger = violation_logger or get_violation_logger()
        self.on_exit_callback = on_exit_callback
        self.current_sort_column = None
        self.current_sort_reverse = False
        
    def create_violation_log_view(self):
        """Create the violation log viewer interface"""
        # Clear parent frame
        for widget in self.parent_frame.winfo_children():
            widget.destroy()
        
        # Main container
        main_container = tk.Frame(self.parent_frame, bg='#1a1a1a')
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Header
        header_frame = tk.Frame(main_container, bg='#2a2a2a', height=80)
        header_frame.pack(fill=tk.X, pady=(0, 10))
        header_frame.pack_propagate(False)
        
        tk.Label(header_frame, text="Violation Log & Reports", 
                font=('Segoe UI', 24, 'bold'), bg='#2a2a2a', fg='#ffffff').pack(side=tk.LEFT, padx=20, pady=20)
        
        # Control buttons
        btn_frame = tk.Frame(header_frame, bg='#2a2a2a')
        btn_frame.pack(side=tk.RIGHT, padx=20, pady=15)
        
        # Add Back to Violations button
        if self.on_exit_callback:
            tk.Button(btn_frame, text="← Back to Violations", command=self.on_exit_callback,
                     bg='#e74c3c', fg='#ffffff', font=('Segoe UI', 12, 'bold'),
                     padx=20, pady=8, relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, padx=5)
        
        tk.Button(btn_frame, text="🔄 Refresh", command=self.refresh_data,
                 bg='#3498db', fg='#ffffff', font=('Segoe UI', 10, 'bold'),
                 padx=15, pady=5, relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, padx=5)
        
        tk.Button(btn_frame, text="📊 Export JSON", command=lambda: self.export_report('json'),
                 bg='#2ecc71', fg='#ffffff', font=('Segoe UI', 10, 'bold'),
                 padx=15, pady=5, relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, padx=5)
        
        tk.Button(btn_frame, text="📋 Export CSV", command=lambda: self.export_report('csv'),
                 bg='#f39c12', fg='#ffffff', font=('Segoe UI', 10, 'bold'),
                 padx=15, pady=5, relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, padx=5)
        
        tk.Button(btn_frame, text="🗑️ Clear Logs", command=self.clear_logs,
                 bg='#e67e22', fg='#ffffff', font=('Segoe UI', 10, 'bold'),
                 padx=15, pady=5, relief=tk.FLAT, cursor='hand2').pack(side=tk.LEFT, padx=5)
        
        # Statistics panel
        self.create_statistics_panel(main_container)        
        # Create notebook for different views - removed Recent Violations tab
        notebook = ttk.Notebook(main_container)
        notebook.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Configure notebook style
        style = ttk.Style()
        style.theme_use('default')
        style.configure('TNotebook', background='#1a1a1a', borderwidth=0)
        style.configure('TNotebook.Tab', background='#2a2a2a', foreground='#ffffff', 
                       padding=[30, 15], font=('Segoe UI', 13, 'bold'))
        style.map('TNotebook.Tab', background=[('selected', '#3498db')], 
                 foreground=[('selected', '#ffffff')])
        
        # Violation Log Tab
        log_frame = tk.Frame(notebook, bg='#1a1a1a')
        notebook.add(log_frame, text='📋 Violation Log')
        self.create_violation_log_table(log_frame)
        
        # Player Statistics Tab
        stats_frame = tk.Frame(notebook, bg='#1a1a1a')
        notebook.add(stats_frame, text='👥 Player Statistics')
        self.create_player_statistics_table(stats_frame)
        
        return main_container
    
    def create_statistics_panel(self, parent):
        """Create statistics overview panel"""
        stats_frame = tk.Frame(parent, bg='#2a2a2a', height=100)
        stats_frame.pack(fill=tk.X, padx=20, pady=10)
        stats_frame.pack_propagate(False)
        
        # Get violation summary
        summary = self.violation_logger.get_violation_summary()
        
        # Statistics cards - removed "Last Updated"
        stats = [
            ("Total Violations", summary['total_violations'], '#e74c3c'),
            ("Unique Players", summary['unique_players'], '#3498db'),
            ("Active Session", "Running", '#2ecc71')
        ]
        
        for i, (label, value, color) in enumerate(stats):
            card = tk.Frame(stats_frame, bg=color, width=250, height=80)
            card.pack(side=tk.LEFT, padx=15, pady=10, fill=tk.Y)
            card.pack_propagate(False)
            
            tk.Label(card, text=str(value), font=('Segoe UI', 24, 'bold'), 
                    bg=color, fg='#ffffff').pack(pady=(12, 0))
            tk.Label(card, text=label, font=('Segoe UI', 12, 'bold'), 
                    bg=color, fg='#ffffff').pack()
    
    def create_violation_log_table(self, parent):
        """Create violation log table with sorting"""
        # Table frame
        table_frame = tk.Frame(parent, bg='#1a1a1a')
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Configure treeview style for better visibility
        style = ttk.Style()
        style.theme_use('default')
        
        # Configure treeview colors for better visibility
        style.configure('Treeview', 
                       background='#2a2a2a',
                       foreground='#ffffff',
                       fieldbackground='#2a2a2a',
                       font=('Segoe UI', 11))
        
        style.configure('Treeview.Heading',
                       background='#3498db',
                       foreground='#ffffff',
                       font=('Segoe UI', 12, 'bold'))
        
        style.map('Treeview',
                 background=[('selected', '#3498db')],
                 foreground=[('selected', '#ffffff')])
        
        style.map('Treeview.Heading',
                 background=[('active', '#2980b9')])
        
        # Treeview for violation log
        columns = ('ID', 'Player', 'Time', 'Frame', 'Count', 'Status')
        self.violation_tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=15)

        # Configure columns with better widths
        column_widths = {'ID': 140, 'Player': 90, 'Time': 180, 'Frame': 90,
                        'Count': 80, 'Status': 100}
        
        for col in columns:
            self.violation_tree.heading(col, text=col, 
                                      command=lambda c=col: self.sort_violation_table(c))
            self.violation_tree.column(col, width=column_widths.get(col, 100), anchor='center')
        
        # Scrollbars
        v_scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.violation_tree.yview)
        h_scrollbar = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL, command=self.violation_tree.xview)
        self.violation_tree.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
        
        # Pack table and scrollbars
        self.violation_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Bind double-click event
        self.violation_tree.bind('<Double-1>', self.on_violation_double_click)
        
        # Load data
        self.populate_violation_table()
    
    def create_player_statistics_table(self, parent):
        """Create player statistics table"""
        # Table frame
        table_frame = tk.Frame(parent, bg='#1a1a1a')
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Configure treeview style for better visibility
        style = ttk.Style()
        
        # Configure player stats treeview colors
        style.configure('PlayerStats.Treeview', 
                       background='#2a2a2a',
                       foreground='#ffffff',
                       fieldbackground='#2a2a2a',
                       font=('Segoe UI', 11))
        
        style.configure('PlayerStats.Treeview.Heading',
                       background='#2ecc71',
                       foreground='#ffffff',
                       font=('Segoe UI', 12, 'bold'))
        
        style.map('PlayerStats.Treeview',
                 background=[('selected', '#2ecc71')],
                 foreground=[('selected', '#ffffff')])
        
        style.map('PlayerStats.Treeview.Heading',
                 background=[('active', '#27ae60')])
        
        # Treeview for player stats
        columns = ('Player ID', 'Total Violations', 'First Violation', 'Last Violation')
        self.player_tree = ttk.Treeview(table_frame, columns=columns, show='headings', height=15, style='PlayerStats.Treeview')
        
        # Configure columns with better widths
        column_widths = {'Player ID': 150, 'Total Violations': 180, 'First Violation': 200, 'Last Violation': 200}
        
        for col in columns:
            self.player_tree.heading(col, text=col)
            self.player_tree.column(col, width=column_widths.get(col, 150), anchor='center')
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.player_tree.yview)
        self.player_tree.configure(yscrollcommand=scrollbar.set)
        
        # Pack
        self.player_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Load data
        self.populate_player_statistics()
    

    
    def populate_violation_table(self):
        """Populate violation table with data"""
        # Clear existing data
        for item in self.violation_tree.get_children():
            self.violation_tree.delete(item)
        
        # Get violations
        summary = self.violation_logger.get_violation_summary()
        violations = self.violation_logger.violation_log.get('violations', [])
        
        for violation in violations:
            # Format timestamp
            try:
                time_obj = datetime.fromisoformat(violation['timestamp'].replace('Z', '+00:00'))
                time_str = time_obj.strftime('%m/%d %H:%M:%S')
            except (ValueError, KeyError):
                time_str = str(violation.get('timestamp', ''))[:16]
            
            values = (
                violation['violation_id'][:18] + '...' if len(violation['violation_id']) > 18 else violation['violation_id'],
                f"P{violation['player_id']}",
                time_str,
                violation['frame_number'],
                violation['violation_count_for_player'],
                violation.get('status', 'active')
            )
            
            self.violation_tree.insert('', 'end', values=values)
    
    def populate_player_statistics(self):
        """Populate player statistics table"""
        # Clear existing data
        for item in self.player_tree.get_children():
            self.player_tree.delete(item)
        
        # Get player stats
        summary = self.violation_logger.get_violation_summary()
        player_stats = summary.get('player_stats', {})
        
        for player_id, stats in player_stats.items():
            # Format timestamps
            try:
                first_time = datetime.fromisoformat(stats['first_violation'].replace('Z', '+00:00')).strftime('%m/%d %H:%M')
                last_time = datetime.fromisoformat(stats['last_violation'].replace('Z', '+00:00')).strftime('%m/%d %H:%M')
            except (ValueError, KeyError):
                first_time = str(stats.get('first_violation', ''))[:16]
                last_time = str(stats.get('last_violation', ''))[:16]
            
            values = (
                f"Player {player_id}",
                stats['total_violations'],
                first_time,
                last_time
            )
            
            self.player_tree.insert('', 'end', values=values)
    
    def sort_violation_table(self, column):
        """Sort violation table by column"""
        # Toggle sort direction
        if self.current_sort_column == column:
            self.current_sort_reverse = not self.current_sort_reverse
        else:
            self.current_sort_reverse = False
        
        self.current_sort_column = column
        
        # Get data and sort
        data = []
        for item in self.violation_tree.get_children():
            values = self.violation_tree.item(item)['values']
            data.append((values, item))
        
        # Sort by column index
        col_index = self.violation_tree['columns'].index(column)
        
        try:
            # Try numeric sort first
            data.sort(key=lambda x: float(x[0][col_index]), reverse=self.current_sort_reverse)
        except (ValueError, TypeError):
            # Fall back to string sort
            data.sort(key=lambda x: str(x[0][col_index]), reverse=self.current_sort_reverse)
        
        # Rearrange items
        for index, (values, item) in enumerate(data):
            self.violation_tree.move(item, '', index)
    
    def on_violation_double_click(self, event):
        """Handle double-click on violation entry"""
        selection = self.violation_tree.selection()
        if selection:
            item = self.violation_tree.item(selection[0])
            violation_id = item['values'][0]
            
            # Find full violation data
            violations = self.violation_logger.violation_log.get('violations', [])
            violation_data = None
            for v in violations:
                if v['violation_id'].startswith(violation_id.replace('...', '')):
                    violation_data = v
                    break
            
            if violation_data:
                self.show_violation_details(violation_data)
    
    def show_violation_details(self, violation_data):
        """Show detailed violation information in popup"""
        detail_window = tk.Toplevel()
        detail_window.title(f"Violation Details - {violation_data['violation_id']}")
        detail_window.geometry("600x500")
        detail_window.configure(bg='#1a1a1a')
        
        # Title
        tk.Label(detail_window, text=f"Violation Details", 
                font=('Segoe UI', 18, 'bold'), bg='#1a1a1a', fg='#ffffff').pack(pady=20)
        
        # Details frame
        details_frame = tk.Frame(detail_window, bg='#2a2a2a')
        details_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Create detail rows
        details = [
            ("Violation ID", violation_data['violation_id']),
            ("Player ID", f"Player {violation_data['player_id']}"),
            ("Timestamp", violation_data['timestamp']),
            ("Frame Number", violation_data['frame_number']),
            ("Player Violation Count", violation_data['violation_count_for_player']),
            ("Status", violation_data.get('status', 'active')),
            ("Screenshot Path", violation_data.get('screenshot_path', 'N/A')),
            ("Video Path", violation_data.get('video_path', 'N/A')),
            ("Boundary Point", str(violation_data.get('boundary_point', 'N/A')))
        ]
        
        for i, (label, value) in enumerate(details):
            row = tk.Frame(details_frame, bg='#2a2a2a')
            row.pack(fill=tk.X, pady=5, padx=10)
            
            tk.Label(row, text=f"{label}:", font=('Segoe UI', 11, 'bold'), 
                    bg='#2a2a2a', fg='#ffffff', width=20, anchor='w').pack(side=tk.LEFT)
            tk.Label(row, text=str(value), font=('Segoe UI', 11), 
                    bg='#2a2a2a', fg='#cccccc', anchor='w').pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Close button
        tk.Button(detail_window, text="Close", command=detail_window.destroy,
                 bg='#e74c3c', fg='#ffffff', font=('Segoe UI', 12, 'bold'),
                 padx=30, pady=10, relief=tk.FLAT, cursor='hand2').pack(pady=20)
    
    def refresh_data(self):
        """Refresh all data in the viewer"""
        self.populate_violation_table()
        self.populate_player_statistics()
        messagebox.showinfo("Refresh", "Data refreshed successfully!")
    
    def export_report(self, format_type):
        """Export violation report to logs/ folder"""
        try:
            file_path = self.violation_logger.export_report(format_type)
            messagebox.showinfo("Export Success", f"Report exported to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export report:\n{str(e)}")
    
    def clear_logs(self):
        """Clear all violation logs with confirmation"""
        if messagebox.askyesno("Confirm Clear",
                              "Are you sure you want to clear ALL violation logs?\n\nThis action cannot be undone."):
            try:
                self.violation_logger.clear_logs()
                self.refresh_data()
                messagebox.showinfo("Clear Success", "All violation logs have been cleared.")
            except Exception as e:
                messagebox.showerror("Clear Error", f"Failed to clear logs:\n{str(e)}")

if __name__ == "__main__":
    # Test the violation viewer
    root = tk.Tk()
    root.title("Violation Viewer Test")
    root.geometry("1200x800")
    root.configure(bg='#1a1a1a')
    
    # Create test frame
    test_frame = tk.Frame(root, bg='#1a1a1a')
    test_frame.pack(fill=tk.BOTH, expand=True)
    
    # Create viewer with exit callback
    def on_exit():
        print("Exit callback triggered")
        root.quit()
    
    viewer = ViolationViewer(test_frame, on_exit_callback=on_exit)
    viewer.create_violation_log_view()
    
    root.mainloop()