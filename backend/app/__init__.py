"""
MiroFish Backend - Flask Application Factory
MiroFish Backend - Nhà máy ứng dụng Flask
"""

import os
import warnings

# Suppress multiprocessing resource_tracker warnings (from third-party libraries like transformers)
# Must be set before all other imports
# Ngăn chặn các cảnh báo multiprocessing resource_tracker (từ các thư viện bên thứ ba như transformers)
# Phải được thiết lập trước tất cả các import khác
warnings.filterwarnings("ignore", message=".*resource_tracker.*")

from flask import Flask, request
from flask_cors import CORS

from .config import Config
from .utils.logger import setup_logger, get_logger


def create_app(config_class=Config):
    """
    Flask Application Factory Function
    Hàm nhà máy ứng dụng Flask
    """
    app = Flask(__name__)
    app.config.from_object(config_class)
    
    # Set JSON encoding: ensure Chinese (and other non-ASCII) characters are displayed directly
    # Flask >= 2.3 uses app.json.ensure_ascii, older versions use JSON_AS_ASCII configuration
    # Thiết lập mã hóa JSON: đảm bảo các ký tự không phải ASCII được hiển thị trực tiếp
    if hasattr(app, 'json') and hasattr(app.json, 'ensure_ascii'):
        app.json.ensure_ascii = False
    
    # Setup logging
    # Thiết lập nhật ký
    logger = setup_logger('mirofish')
    
    # Only print startup info in the reloader child process (avoid printing twice in debug mode)
    # Chỉ in thông tin khởi động trong tiến trình con reloader (tránh in hai lần trong chế độ debug)
    is_reloader_process = os.environ.get('WERKZEUG_RUN_MAIN') == 'true'
    debug_mode = app.config.get('DEBUG', False)
    should_log_startup = not debug_mode or is_reloader_process
    
    if should_log_startup:
        logger.info("=" * 50)
        logger.info("MiroFish Backend starting...")
        logger.info("=" * 50)
    
    # Enable CORS
    # Bật CORS
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    
    # Register simulation process cleanup function (ensure all simulation processes are terminated when the server closes)
    # Đăng ký hàm dọn dẹp tiến trình mô phỏng (đảm bảo tất cả các tiến trình mô phỏng được kết thúc khi máy chủ đóng)
    from .services.simulation_runner import SimulationRunner
    SimulationRunner.register_cleanup()
    if should_log_startup:
        logger.info("Simulation process cleanup function registered - Đã đăng ký hàm dọn dẹp tiến trình mô phỏng")
    
    # Request logging middleware
    # Middleware nhật ký yêu cầu
    @app.before_request
    def log_request():
        logger = get_logger('mirofish.request')
        logger.debug(f"Request: {request.method} {request.path}")
        if request.content_type and 'json' in request.content_type:
            logger.debug(f"Request body: {request.get_json(silent=True)}")
    
    @app.after_request
    def log_response(response):
        logger = get_logger('mirofish.request')
        logger.debug(f"Response: {response.status_code}")
        return response
    
    # Register Blueprints
    # Đăng ký Blueprints
    from .api import graph_bp, simulation_bp, report_bp
    app.register_blueprint(graph_bp, url_prefix='/api/graph')
    app.register_blueprint(simulation_bp, url_prefix='/api/simulation')
    app.register_blueprint(report_bp, url_prefix='/api/report')
    
    # Health check
    # Kiểm tra sức khỏe dịch vụ
    @app.route('/health')
    def health():
        return {'status': 'ok', 'service': 'MiroFish Backend'}
    
    if should_log_startup:
        logger.info("MiroFish Backend startup complete - Khởi động MiroFish Backend hoàn tất")
    
    return app

