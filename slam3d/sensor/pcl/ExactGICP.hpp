#pragma once

#include <pcl/registration/gicp.h>

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

namespace slam3d
{
	/**
	 * @class ExactGICP
	 * @brief Generalized-ICP of PCL with another solver for the transformation between fixed pairs of points.
	 * @details PCL searches this transformation with BFGS and evaluates the cost with a transformation in
	 * single precision. Close to the minimum the rounding hides the remaining improvement, so it stops early,
	 * at a place that depends on the last digits of the guess. This class goes to the minimum with
	 * Gauss-Newton steps in double precision. The search for the pairs is the one of PCL.
	 *
	 * Without structure in the scans (e.g. on flat ground) the minimum can be far from the guess. The cost
	 * therefore has an optional additional term, which pulls the position of the source cloud towards the guess:
	 *
	 *   mean cost of the pairs + weight * |position - position of the guess|^2
	 *
	 * The rotation is not pulled.
	 */
	template <typename PointSource, typename PointTarget>
	class ExactGICP : public pcl::GeneralizedIterativeClosestPoint<PointSource, PointTarget>
	{
		using Base = pcl::GeneralizedIterativeClosestPoint<PointSource, PointTarget>;

	public:
		using Matrix4 = typename Base::Matrix4;
		using PointCloudSource = typename Base::PointCloudSource;

		/**
		 * @param weight weight of the pull towards the guess [1/m^2], 0 switches it off
		 */
		explicit ExactGICP(double weight = 0)
		: mPullWeight(weight), mGuessPosition(Eigen::Vector3d::Zero())
		{
			this->reg_name_ = "ExactGICP";
			this->rigid_transformation_estimation_ =
				[this](const auto& source, const auto& source_indices,
				       const auto& target, const auto& target_indices, Matrix4& tf)
				{
					minimize(source, source_indices, target, target_indices, tf);
				};
		}

		// The function set in the constructor refers to this object
		ExactGICP(const ExactGICP&) = delete;
		ExactGICP& operator=(const ExactGICP&) = delete;

	protected:
		void computeTransformation(PointCloudSource& output, const Matrix4& guess) override
		{
			mGuessPosition = guess.template block<3,1>(0,3).template cast<double>();
			Base::computeTransformation(output, guess);
		}

	private:
		using Matrix6 = Eigen::Matrix<double,6,6>;
		using Vector6 = Eigen::Matrix<double,6,1>;

		// Derivative of a transformed point by a small translation and rotation, r is the point relative to the centre of rotation
		static Eigen::Matrix<double,3,6> jacobian(const Eigen::Vector3d& r)
		{
			Eigen::Matrix<double,3,6> J;
			J.leftCols<3>().setIdentity();
			J.rightCols<3>() <<      0,  r.z(), -r.y(),
			                    -r.z(),      0,  r.x(),
			                     r.y(), -r.x(),      0;
			return J;
		}

		/**
		 * @param source cloud, already moved by the guess
		 * @param tf in: transformation of the last iteration relative to the guess, out: the new one
		 */
		template <typename Source, typename Target, typename Indices>
		void minimize(const Source& source, const Indices& source_indices,
		              const Target& target, const Indices& target_indices, Matrix4& tf) const
		{
			const size_t pairs = source_indices.size();
			if(pairs < 4)
			{
				PCL_THROW_EXCEPTION(pcl::NotEnoughPointsException,
					"[slam3d::ExactGICP] Need at least 4 pairs of points, but there are only " << pairs << "!");
			}

			Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
			T.translation() = tf.template block<3,1>(0,3).template cast<double>();
			T.linear() = Eigen::Quaterniond(Eigen::Matrix3d(tf.template block<3,3>(0,0).template cast<double>()))
				.normalized().toRotationMatrix();

			for(int step = 0; step < this->max_inner_iterations_; ++step)
			{
				Matrix6 H = Matrix6::Zero();
				Vector6 b = Vector6::Zero();
				for(size_t i = 0; i < pairs; ++i)
				{
					const Eigen::Vector3d p = T * source[source_indices[i]].getVector3fMap().template cast<double>();
					const Eigen::Vector3d q = target[target_indices[i]].getVector3fMap().template cast<double>();
					const Eigen::Matrix<double,3,6> J = jacobian(p - T.translation());
					const Eigen::Matrix<double,6,3> JM = J.transpose() * this->mahalanobis(source_indices[i]);
					H += JM * J;
					b += JM * (p - q);
				}
				if(mPullWeight > 0)
				{
					// H and b are sums over the pairs, the weight is relative to their mean
					const double weight = mPullWeight * pairs;
					const Eigen::Vector3d position = T * mGuessPosition;
					const Eigen::Matrix<double,3,6> J = jacobian(position - T.translation());
					H += weight * J.transpose() * J;
					b += weight * J.transpose() * (position - mGuessPosition);
				}

				const Vector6 x = -H.ldlt().solve(b);
				if(!x.allFinite())
				{
					PCL_THROW_EXCEPTION(pcl::SolverDidntConvergeException,
						"[slam3d::ExactGICP] The pairs of points do not define a transformation!");
				}
				const Eigen::Vector3d rotation = x.tail<3>();
				T.translation() += x.head<3>();
				if(rotation.norm() > 0)
					T.linear() = Eigen::AngleAxisd(rotation.norm(), rotation.normalized()).toRotationMatrix() * T.linear();
				if(x.norm() < 1e-12)
					break;
			}
			tf = T.matrix().template cast<typename Matrix4::Scalar>();
		}

		double mPullWeight;
		Eigen::Vector3d mGuessPosition;
	};
}
