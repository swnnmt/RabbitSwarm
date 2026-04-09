"""
RabbitSwarm Backend Entry Point
"""

import os
import sys

# Fix Windows console garbled characters: set UTF-8 encoding before all imports
# Khắc phục lỗi ký tự tiếng Việt trên console Windows: thiết lập mã hóa UTF-8 trước khi import
if sys.platform == 'win32':
    # Set environment variable to ensure Python uses UTF-8
    # Đặt biến môi trường để đảm bảo Python sử dụng UTF-8
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
    # Reconfigure standard output streams to UTF-8
    # Cấu hình lại luồng xuất chuẩn sang UTF-8
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Add project root directory to path
# Thêm thư mục gốc của dự án vào đường dẫn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import create_app
from app.config import Config


def main():
    """Main function"""
    # Validate configuration
    # Xác thực cấu hình
    errors = Config.validate()
    if errors:
        print("Configuration errors:")
        for err in errors:
            print(f"  - {err}")
        print("\nPlease check the .env file for configuration")
        sys.exit(1)
    
    # Create application
    # Tạo ứng dụng
    app = create_app()
    
    # Get runtime configuration
    # Lấy cấu hình thời gian chạy
    host = os.environ.get('FLASK_HOST', '0.0.0.0')
    port = int(os.environ.get('FLASK_PORT', 5001))
    debug = Config.DEBUG
    
    # Start service
    # Khởi động dịch vụ
    app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == '__main__':
    main()

