"""
Canada-style Payroll Calculation System for Face Attendance System
"""

import datetime
import csv
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class PayrollConfig:
    """Configuration for payroll calculations"""
    regular_hourly_rate: float = 20.0  # CAD $20/hour
    overtime_multiplier: float = 1.5   # 1.5x for overtime
    overtime_threshold: float = 40.0   # hours per week
    lunch_break_hours: float = 0.5     # 0.5 hours deducted per day
    pay_period_days: int = 14          # bi-weekly (14 days)


class Employee:
    """Represents an employee with their attendance and payroll data"""
    
    def __init__(self, employee_id: str, name: str, config: PayrollConfig):
        self.employee_id = employee_id
        self.name = name
        self.config = config
        self.daily_records: List[Dict] = []
        self.weekly_hours: Dict[str, float] = {}  # week_key -> total_hours
        self.last_pay_period_end: Optional[datetime.date] = None
    
    def add_daily_record(self, date: datetime.date, time_in: datetime.time, 
                        time_out: datetime.time) -> Dict:
        """Add a daily attendance record and calculate salary"""
        daily_hours = self._calculate_daily_hours(time_in, time_out)
        daily_salary = self._calculate_daily_salary(daily_hours)
        
        record = {
            'date': date,
            'time_in': time_in,
            'time_out': time_out,
            'daily_hours': daily_hours,
            'daily_salary': daily_salary
        }
        
        self.daily_records.append(record)
        self._update_weekly_hours(date, daily_hours)
        
        return record
    
    def _calculate_daily_hours(self, time_in: datetime.time, time_out: datetime.time) -> float:
        """Calculate daily working hours minus lunch break"""
        # Convert times to datetime for easier calculation
        time_in_dt = datetime.datetime.combine(datetime.date.today(), time_in)
        time_out_dt = datetime.datetime.combine(datetime.date.today(), time_out)
        
        # Handle case where time_out is next day
        if time_out < time_in:
            time_out_dt += datetime.timedelta(days=1)
        
        total_hours = (time_out_dt - time_in_dt).total_seconds() / 3600
        working_hours = max(0, total_hours - self.config.lunch_break_hours)
        
        return round(working_hours, 2)
    
    def _calculate_daily_salary(self, daily_hours: float) -> float:
        """Calculate daily salary based on hours worked"""
        # Get current week's total hours including this day
        current_week = self._get_week_key(datetime.date.today())
        weekly_total = self.weekly_hours.get(current_week, 0) + daily_hours
        
        if weekly_total <= self.config.overtime_threshold:
            # All hours are regular rate
            daily_salary = daily_hours * self.config.regular_hourly_rate
        else:
            # Some hours are overtime
            if self.weekly_hours.get(current_week, 0) >= self.config.overtime_threshold:
                # All hours this day are overtime
                daily_salary = daily_hours * self.config.regular_hourly_rate * self.config.overtime_multiplier
            else:
                # Mix of regular and overtime hours
                regular_hours = self.config.overtime_threshold - self.weekly_hours.get(current_week, 0)
                overtime_hours = daily_hours - regular_hours
                
                daily_salary = (regular_hours * self.config.regular_hourly_rate + 
                              overtime_hours * self.config.regular_hourly_rate * self.config.overtime_multiplier)
        
        return round(daily_salary, 2)
    
    def _update_weekly_hours(self, date: datetime.date, daily_hours: float):
        """Update weekly hours tracking"""
        week_key = self._get_week_key(date)
        self.weekly_hours[week_key] = self.weekly_hours.get(week_key, 0) + daily_hours
    
    def _get_week_key(self, date: datetime.date) -> str:
        """Get week identifier for tracking weekly hours"""
        # Start of week (Monday)
        start_of_week = date - datetime.timedelta(days=date.weekday())
        return start_of_week.strftime("%Y-%W")
    
    def get_pay_period_summary(self, start_date: datetime.date, end_date: datetime.date) -> Dict:
        """Calculate summary for a pay period"""
        total_hours = 0
        total_salary = 0
        
        for record in self.daily_records:
            if start_date <= record['date'] <= end_date:
                total_hours += record['daily_hours']
                total_salary += record['daily_salary']
        
        return {
            'employee_id': self.employee_id,
            'start_date': start_date,
            'end_date': end_date,
            'total_hours': round(total_hours, 2),
            'total_salary': round(total_salary, 2)
        }


class PayrollCalculator:
    """Main payroll calculation system"""
    
    def __init__(self, log_file_path: str, config: Optional[PayrollConfig] = None):
        self.log_file_path = log_file_path
        self.config = config or PayrollConfig()
        self.employees: Dict[str, Employee] = {}
        self._load_existing_data()
    
    def _load_existing_data(self):
        """Load existing attendance data and employee records"""
        if not os.path.exists(self.log_file_path):
            return
        
        with open(self.log_file_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 3 and not row[0].startswith('SUMMARY:'):
                    # Existing attendance record: name, datetime, in/out
                    if len(row) == 3:
                        self._process_legacy_record(row)
                    # New payroll record: date, employee_id, time_in, time_out, daily_hours, daily_salary
                    elif len(row) == 6:
                        self._process_payroll_record(row)
    
    def _process_legacy_record(self, row: List[str]):
        """Process legacy attendance records"""
        name, datetime_str, action = row
        try:
            dt = datetime.datetime.fromisoformat(datetime_str)
            date = dt.date()
            time = dt.time()
            
            if name not in self.employees:
                # Create employee ID from name
                employee_id = f"E{len(self.employees) + 1:03d}"
                self.employees[name] = Employee(employee_id, name, self.config)
            
            # Store time_in/time_out for later processing
            employee = self.employees[name]
            if not hasattr(employee, '_pending_times'):
                employee._pending_times = {}
            
            if action == 'in':
                employee._pending_times[date] = {'time_in': time}
            elif action == 'out' and date in employee._pending_times:
                employee._pending_times[date]['time_out'] = time
                # Process complete day
                times = employee._pending_times[date]
                if 'time_in' in times and 'time_out' in times:
                    employee.add_daily_record(date, times['time_in'], times['time_out'])
                    del employee._pending_times[date]
        
        except ValueError:
            pass  # Skip invalid records
    
    def _process_payroll_record(self, row: List[str]):
        """Process existing payroll records"""
        date_str, employee_id, time_in_str, time_out_str, daily_hours_str, daily_salary_str = row
        try:
            date = datetime.datetime.strptime(date_str, '%Y-%m-%d').date()
            time_in = datetime.datetime.strptime(time_in_str, '%H:%M').time()
            time_out = datetime.datetime.strptime(time_out_str, '%H:%M').time()
            daily_hours = float(daily_hours_str)
            daily_salary = float(daily_salary_str)
            
            # Find or create employee
            employee = None
            for emp in self.employees.values():
                if emp.employee_id == employee_id:
                    employee = emp
                    break
            
            if not employee:
                employee = Employee(employee_id, f"Employee {employee_id}", self.config)
                self.employees[f"Employee {employee_id}"] = employee
            
            # Add the record
            record = {
                'date': date,
                'time_in': time_in,
                'time_out': time_out,
                'daily_hours': daily_hours,
                'daily_salary': daily_salary
            }
            employee.daily_records.append(record)
            employee._update_weekly_hours(date, daily_hours)
            
        except ValueError:
            pass  # Skip invalid records
    
    def process_attendance(self, employee_name: str, action: str, timestamp: datetime.datetime = None):
        """Process attendance action (in/out) and update payroll"""
        if timestamp is None:
            timestamp = datetime.datetime.now()
        
        date = timestamp.date()
        time = timestamp.time()
        
        # Get or create employee
        if employee_name not in self.employees:
            employee_id = f"E{len(self.employees) + 1:03d}"
            self.employees[employee_name] = Employee(employee_id, employee_name, self.config)
        
        employee = self.employees[employee_name]
        
        # Initialize pending times if needed
        if not hasattr(employee, '_pending_times'):
            employee._pending_times = {}
        
        if action == 'in':
            employee._pending_times[date] = {'time_in': time}
        elif action == 'out':
            if date not in employee._pending_times:
                employee._pending_times[date] = {}
            employee._pending_times[date]['time_out'] = time
            
            # Process complete day if we have both times
            times = employee._pending_times[date]
            if 'time_in' in times and 'time_out' in times:
                record = employee.add_daily_record(date, times['time_in'], times['time_out'])
                self._write_daily_record(record, employee)
                del employee._pending_times[date]
                
                # Check if we need to generate a pay period summary
                self._check_and_generate_summary(employee)
    
    def _write_daily_record(self, record: Dict, employee: Employee):
        """Write daily record to log file"""
        with open(self.log_file_path, 'a', newline='', encoding='utf-8') as f:
            # Write CSV format for data processing
            writer = csv.writer(f)
            writer.writerow([
                record['date'].strftime('%Y-%m-%d'),
                employee.employee_id,
                record['time_in'].strftime('%H:%M'),
                record['time_out'].strftime('%H:%M'),
                record['daily_hours'],
                record['daily_salary']
            ])
            
            # Write human-readable format for log
            f.write(f"PAYROLL: {employee.name} ({employee.employee_id}) - {record['date'].strftime('%Y-%m-%d')}: "
                   f"{record['time_in'].strftime('%H:%M')} to {record['time_out'].strftime('%H:%M')} "
                   f"({record['daily_hours']} hours worked, ${record['daily_salary']:.2f} earned)\n")
    
    def _check_and_generate_summary(self, employee: Employee):
        """Check if it's time to generate a pay period summary"""
        if not employee.daily_records:
            return
        
        # Get the date range of all records
        dates = [record['date'] for record in employee.daily_records]
        latest_date = max(dates)
        
        # Check if we need a new summary
        if employee.last_pay_period_end is None:
            # First time - check if we have enough days for a summary
            earliest_date = min(dates)
            if (latest_date - earliest_date).days >= self.config.pay_period_days - 1:
                self._generate_pay_period_summary(employee, earliest_date, latest_date)
        else:
            # Check if enough time has passed since last summary
            if (latest_date - employee.last_pay_period_end).days >= self.config.pay_period_days:
                start_date = employee.last_pay_period_end + datetime.timedelta(days=1)
                self._generate_pay_period_summary(employee, start_date, latest_date)
    
    def _generate_pay_period_summary(self, employee: Employee, start_date: datetime.date, end_date: datetime.date):
        """Generate and write pay period summary"""
        summary = employee.get_pay_period_summary(start_date, end_date)
        
        with open(self.log_file_path, 'a', newline='', encoding='utf-8') as f:
            # Write CSV format for data processing
            writer = csv.writer(f)
            writer.writerow([
                f"SUMMARY: {start_date.strftime('%Y-%m-%d')} - {end_date.strftime('%Y-%m-%d')}",
                summary['employee_id'],
                summary['total_hours'],
                summary['total_salary']
            ])
            
            # Write human-readable format for log
            f.write(f"PAYROLL SUMMARY: {employee.name} ({employee.employee_id}) - "
                   f"Pay Period {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}: "
                   f"Total {summary['total_hours']} hours worked, ${summary['total_salary']:.2f} earned\n")
            
            # Calculate and log breakdown
            regular_hours = min(summary['total_hours'], self.config.overtime_threshold * 2)  # 2 weeks
            overtime_hours = max(0, summary['total_hours'] - (self.config.overtime_threshold * 2))
            regular_pay = regular_hours * self.config.regular_hourly_rate
            overtime_pay = overtime_hours * self.config.regular_hourly_rate * self.config.overtime_multiplier
            
            f.write(f"PAYROLL BREAKDOWN: Regular hours: {regular_hours} × ${self.config.regular_hourly_rate:.2f} = ${regular_pay:.2f}, "
                   f"Overtime hours: {overtime_hours} × ${self.config.regular_hourly_rate * self.config.overtime_multiplier:.2f} = ${overtime_pay:.2f}\n")
        
        employee.last_pay_period_end = end_date
    
    def get_employee_summary(self, employee_name: str) -> Optional[Dict]:
        """Get current summary for an employee"""
        if employee_name not in self.employees:
            return None
        
        employee = self.employees[employee_name]
        if not employee.daily_records:
            return None
        
        dates = [record['date'] for record in employee.daily_records]
        return employee.get_pay_period_summary(min(dates), max(dates))
    
    def update_config(self, **kwargs):
        """Update payroll configuration"""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        # Recalculate all existing records with new config
        for employee in self.employees.values():
            employee.config = self.config
            # Clear and recalculate all records
            old_records = employee.daily_records.copy()
            employee.daily_records = []
            employee.weekly_hours = {}
            
            for record in old_records:
                employee.add_daily_record(record['date'], record['time_in'], record['time_out'])
