"""
Utility functions for managing the payroll system
"""

import datetime
import csv
from payroll_system import PayrollCalculator, PayrollConfig


def convert_legacy_log_to_payroll_format(legacy_log_file: str, new_log_file: str):
    """Convert existing attendance log to new payroll format"""
    
    print(f"Converting {legacy_log_file} to new payroll format...")
    
    # Initialize payroll calculator
    config = PayrollConfig()
    calculator = PayrollCalculator(new_log_file, config)
    
    # Read legacy log and process
    with open(legacy_log_file, 'r') as f:
        lines = f.readlines()
    
    pending_attendance = {}  # name -> {date: {'in': time, 'out': time}}
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('SUMMARY:'):
            continue
            
        parts = line.split(',')
        if len(parts) >= 3:
            name, datetime_str, action = parts[0], parts[1], parts[2]
            
            try:
                dt = datetime.datetime.fromisoformat(datetime_str)
                date = dt.date()
                time = dt.time()
                
                if name not in pending_attendance:
                    pending_attendance[name] = {}
                
                if date not in pending_attendance[name]:
                    pending_attendance[name][date] = {}
                
                if action == 'in':
                    pending_attendance[name][date]['in'] = time
                elif action == 'out':
                    pending_attendance[name][date]['out'] = time
                    
            except ValueError:
                continue
    
    # Process complete attendance records
    for name, dates in pending_attendance.items():
        for date, times in dates.items():
            if 'in' in times and 'out' in times:
                # Process through payroll system
                login_time = datetime.datetime.combine(date, times['in'])
                logout_time = datetime.datetime.combine(date, times['out'])
                
                calculator.process_attendance(name, 'in', login_time)
                calculator.process_attendance(name, 'out', logout_time)
    
    print(f"Conversion completed. New payroll log saved to {new_log_file}")


def generate_payroll_report(log_file: str, start_date: str = None, end_date: str = None):
    """Generate a detailed payroll report"""
    
    config = PayrollConfig()
    calculator = PayrollCalculator(log_file, config)
    
    print("=== PAYROLL REPORT ===")
    print(f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    if not calculator.employees:
        print("No employee records found.")
        return
    
    total_employees = len(calculator.employees)
    total_payroll = 0
    
    for employee_name, employee in calculator.employees.items():
        print(f"Employee: {employee.name} (ID: {employee.employee_id})")
        print("-" * 50)
        
        if employee.daily_records:
            # Filter by date range if provided
            filtered_records = employee.daily_records
            if start_date and end_date:
                start_dt = datetime.datetime.strptime(start_date, '%Y-%m-%d').date()
                end_dt = datetime.datetime.strptime(end_date, '%Y-%m-%d').date()
                filtered_records = [r for r in employee.daily_records 
                                  if start_dt <= r['date'] <= end_dt]
            
            if filtered_records:
                daily_total = sum(r['daily_salary'] for r in filtered_records)
                hours_total = sum(r['daily_hours'] for r in filtered_records)
                
                print(f"Period: {min(r['date'] for r in filtered_records)} to {max(r['date'] for r in filtered_records)}")
                print(f"Days Worked: {len(filtered_records)}")
                print(f"Total Hours: {hours_total:.2f}")
                print(f"Total Pay: ${daily_total:.2f}")
                
                total_payroll += daily_total
                
                print("\nDaily Breakdown:")
                for record in filtered_records:
                    print(f"  {record['date'].strftime('%Y-%m-%d')}: {record['time_in'].strftime('%H:%M')} - {record['time_out'].strftime('%H:%M')} "
                          f"({record['daily_hours']}h, ${record['daily_salary']:.2f})")
            else:
                print("No records in specified date range.")
        else:
            print("No attendance records.")
        
        print("\n")
    
    print("=" * 60)
    print(f"SUMMARY:")
    print(f"Total Employees: {total_employees}")
    print(f"Total Payroll: ${total_payroll:.2f}")
    print(f"Average per Employee: ${total_payroll/total_employees:.2f}" if total_employees > 0 else "Average per Employee: $0.00")


def update_payroll_config(log_file: str, **config_updates):
    """Update payroll configuration and recalculate existing records"""
    
    print("Updating payroll configuration...")
    
    config = PayrollConfig()
    calculator = PayrollCalculator(log_file, config)
    
    print("Current configuration:")
    print(f"  Regular Rate: ${config.regular_hourly_rate}/hour")
    print(f"  Overtime Multiplier: {config.overtime_multiplier}x")
    print(f"  Overtime Threshold: {config.overtime_threshold} hours/week")
    print(f"  Lunch Break: {config.lunch_break_hours} hours/day")
    print(f"  Pay Period: {config.pay_period_days} days")
    
    # Update configuration
    calculator.update_config(**config_updates)
    
    print("\nNew configuration:")
    print(f"  Regular Rate: ${config.regular_hourly_rate}/hour")
    print(f"  Overtime Multiplier: {config.overtime_multiplier}x")
    print(f"  Overtime Threshold: {config.overtime_threshold} hours/week")
    print(f"  Lunch Break: {config.lunch_break_hours} hours/day")
    print(f"  Pay Period: {config.pay_period_days} days")
    
    print("Configuration updated and records recalculated.")


if __name__ == "__main__":
    # Example usage
    print("Payroll System Utilities")
    print("=======================")
    
    # Uncomment the following lines to use the utilities:
    
    # Convert legacy log
    # convert_legacy_log_to_payroll_format('log.txt', 'payroll_log.txt')
    
    # Generate report
    # generate_payroll_report('log.txt')
    
    # Update configuration
    # update_payroll_config('log.txt', regular_hourly_rate=22.0, overtime_threshold=44.0)
    
    print("Utilities ready. Uncomment the function calls above to use them.")
