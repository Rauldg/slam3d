// slam3d - Frontend for graph-based SLAM
// Copyright (C) 2017 S. Kasperski
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright
//   notice, this list of conditions and the following disclaimer in the
//   documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
// IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
// TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
// PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
// TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
// LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
// NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#pragma once

#include <slam3d/core/Solver.hpp>
#include <boost/thread/mutex.hpp>
#include <set>
#include <string>

namespace slam3d
{	
	/**
	 * @class G2oSolver
	 * @brief A solver for graph otimization that uses the g2o-backend.
	 * @details See: https://github.com/RainerKuemmerle/g2o for documentation
	 * on the backend.
	 */
	class G2oSolver : public Solver
	{
	public:
		G2oSolver(Logger* logger);
		~G2oSolver();
		
		void addVertex(IdType id, const Transform& pose) override;
		void addEdgeSE3(IdType source, IdType target, SE3Constraint::Ptr se3) override;
		void addEdgeGravity(IdType vertex, GravityConstraint::Ptr grav) override;
		void addEdgePosition(IdType vertex, PositionConstraint::Ptr pos) override;
		void addEdgeOrientation(IdType vertex, OrientationConstraint::Ptr orient) override;
		void addEdgePose(IdType vertex, PoseConstraint::Ptr pose) override;
		void setFixed(IdType id) override;
		bool compute(unsigned iterations) override;
		void clear() override;
		void saveGraph(std::string filename) override;
		
		IdPoseVector getCorrections() override;

		/**
		 * @brief Attach a Huber kernel of the given width to the SE3 edges added from now on
		 * that were created by one of the given sensors. All other edges are left untouched.
		 * @details The width is compared to the whitened residual sqrt(e^T * information * e).
		 * For an identity information matrix this is in meters and half-radians.
		 * @param width Kernel width, a value <= 0 disables the kernel (default).
		 * @param sensors Names of the sensors whose SE3 constraints are robustified.
		 */
		void setRobustKernel(double width, const std::set<std::string>& sensors);

	protected:
		IdPoseVector mCorrections;
		bool mInitialized;
		double mRobustKernelWidth;
		std::set<std::string> mRobustKernelSensors;
		boost::mutex mMutex;

	private:
		struct Internal;
		std::unique_ptr<Internal> mInt;
	};
}
