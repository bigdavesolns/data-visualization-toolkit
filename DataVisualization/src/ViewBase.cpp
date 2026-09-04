#include "ViewBase.h"
#include "helpers.h"

ViewBase::ViewBase(const std::string& windowHandle)
	: _title(windowHandle), _handle(windowHandle) {}

bool ViewBase::isActive() const {
	return _windowCreated && cv::getWindowProperty(_handle, cv::WND_PROP_VISIBLE) >= 1.0;
}

void ViewBase::setTitle(const std::string& title) {
	_title = title;
	if (isActive()) cv::setWindowTitle(_handle, _title);
}

void ViewBase::setTitleAddOn(const std::string& addOn) const {
	if (isActive()) cv::setWindowTitle(_handle, _title + addOn);
}

void ViewBase::setMouseInputProcessing(bool enabled, bool showCoordinates) {
	_processMouse = enabled || showCoordinates;
	_showMousePosition = showCoordinates;
	if (isActive()) cv::setMouseCallback(_handle, _processMouse ? mouseCallback : nullptr, _processMouse ? this : nullptr);
}

void ViewBase::invalidateView(bool rebuildBase, bool rebuildOverlay) {
	_redrawBase = _redrawBase || rebuildBase;
	_redrawOverlay = _redrawOverlay || rebuildOverlay;
}

cv::Mat ViewBase::buildOverlay() const { return viewCache.clone(); }

void ViewBase::updateView() {
	if (!isActive()) return;
	if (_redrawBase) viewCache = buildBaseView();
	_redrawBase = false;
	if (viewCache.empty()) return;

	if (_redrawOverlay || _lDragging || _rDragging) cv::imshow(_handle, buildOverlay());
	else cv::imshow(_handle, viewCache);
	_redrawOverlay = false;
}

void ViewBase::fireMouseEvents() {
	if (_mouseMoved) onMouseMove();
	if (_lClick) onLeftClick();
	if (_rClick) onRightClick();
	if (_lDoubleClick) onLeftDoubleClick();
	if (_rDoubleClick) onRightDoubleClick();
	if (_lDraggingDone) onLeftDragDone();
	if (_rDraggingDone) onRightDragDone();
}

void ViewBase::onMouseMove() { _mouseMoved = false; }
void ViewBase::onLeftClick() { _lClick = false; }
void ViewBase::onRightClick() { _rClick = false; }
void ViewBase::onLeftDoubleClick() { _lDoubleClick = false; }
void ViewBase::onRightDoubleClick() { _rDoubleClick = false; }
void ViewBase::onLeftDragDone() { _lDraggingDone = false; }
void ViewBase::onRightDragDone() { _rDraggingDone = false; }

void ViewBase::mouseCallback(int event, int x, int y, int, void* userData) {
	auto* view = static_cast<ViewBase*>(userData);
	if (view == nullptr || !view->_processMouse) return;

	const cv::Point point(x, y);
	if (event == cv::EVENT_MOUSEMOVE) {
		view->_currPos = point;
		view->_mouseMoved = true;
		view->_redrawOverlay = view->_lDragging || view->_rDragging;
		if (view->_showMousePosition) {
			view->setTitleAddOn("  RAW: " + toString(point) + "  IMG: " + toString(view->convertWindowToImageCoordinates(point)));
		}
	}
	else if (event == cv::EVENT_LBUTTONDOWN) {
		view->_lbtnLanding = view->_currPos = point;
		view->_lDragging = true;
	}
	else if (event == cv::EVENT_RBUTTONDOWN) {
		view->_rbtnLanding = view->_currPos = point;
		view->_rDragging = true;
	}
	else if (event == cv::EVENT_LBUTTONUP) {
		view->_currPos = point;
		view->_lDragging = false;
		view->_lDraggingDone = true;
		view->_redrawOverlay = false;
	}
	else if (event == cv::EVENT_RBUTTONUP) {
		view->_currPos = point;
		view->_rDragging = false;
		view->_rDraggingDone = true;
		view->_redrawOverlay = false;
	}
	else if (event == cv::EVENT_LBUTTONDBLCLK) {
		view->_currPos = point;
		view->_lDoubleClick = true;
	}
	else if (event == cv::EVENT_RBUTTONDBLCLK) {
		view->_currPos = point;
		view->_rDoubleClick = true;
	}
}