program test_lle_function
 use sklearn,only:dp,locally_linear_embedding,lle_result,nearest_neighbors,csr_matrix,csr_from_dense
 use sklearn_manifold,only:manifold_lle=>locally_linear_embedding
 use sklearn_locally_linear,only:direct_lle=>locally_linear_embedding
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(locally_linear_embedding)::model
 type(lle_result)::answer,again
 type(nearest_neighbors)::search
 type(legacy_random_state)::rng,reference_rng
 type(csr_matrix)::sparse
 real(dp)::x(24,4),original(24,4),u,v
 real(dp),allocatable::z(:,:),distances(:,:),before(:,:)
 integer,allocatable::indices(:,:),before_indices(:,:)
 integer::i,j,k,solver
 character(20)::arg
 character(8),parameter::methods(4)=[character(8)::'standard','hessian','modified','ltsa']
 character(8),parameter::solvers(2)=[character(8)::'dense','arpack']
 call get_command_argument(1,arg)
 do i=1,24
  do j=1,4
   x(i,j)=sin(.731_dp*i*j)+cos(.213_dp*i*i+.191_dp*j)+.02_dp*i*j
  end do
 end do
 original=x;sparse=csr_from_dense(x)
 select case(arg)
 case('unfitted');answer=locally_linear_embedding(search,11,2);error stop 'unfitted guard missed'
 case('sparse_standard');call search%fit(sparse);answer=locally_linear_embedding(search,11,2);error stop 'sparse guard missed'
 case('method');answer=locally_linear_embedding(x,11,2,method='standard_too_long');error stop 'method guard missed'
 case('solver');answer=locally_linear_embedding(x,11,2,eigen_solver='dense_too_long');error stop 'solver guard missed'
 case('neighbors');answer=locally_linear_embedding(x,0,2);error stop 'neighbor guard missed'
 end select
 model=locally_linear_embedding(n_neighbors=11,n_components=2)
 do k=1,4
  do solver=1,2
   model%method=methods(k);model%eigen_solver=solvers(solver);model%random_state=42
   z=model%fit_transform(x)
   answer=locally_linear_embedding(x,n_neighbors=11,n_components=2,method=methods(k),eigen_solver=solvers(solver),random_state=42)
   call require(maxval(abs(matmul(z,transpose(z))-matmul(answer%embedding,transpose(answer%embedding))))<1.e-9_dp,'functional LLE estimator geometry')
   call require(abs(answer%reconstruction_error-model%reconstruction_error_)<1.e-10_dp,'functional LLE energy')
   call rng%seed(42);call reference_rng%seed(42)
   answer=direct_lle(x,11,2,random_state=rng,method=methods(k),eigen_solver=solvers(solver))
   z=model%fit_transform(x,reference_rng);u=rng%uniform();v=reference_rng%uniform()
   call require(u==v,'functional LLE borrowed RNG state')
   call require(maxval(abs(matmul(z,transpose(z))-matmul(answer%embedding,transpose(answer%embedding))))<1.e-9_dp,'functional LLE borrowed geometry')
   search=nearest_neighbors();search%n_neighbors=3;search%algorithm='ball_tree';search%metric='manhattan';call search%fit(x)
   call search%kneighbors(x(:5,:),before,before_indices,n_neighbors=3)
   answer=manifold_lle(search,11,2,method=methods(k),eigen_solver=solvers(solver),random_state=42)
   call search%kneighbors(x(:5,:),distances,indices,n_neighbors=3)
   call require(all(search%x_==original).and.search%metric=='manhattan'.and.search%n_neighbors==3,'functional LLE preserves neighbor constructor/data')
   call require(all(distances==before).and.all(indices==before_indices),'functional LLE preserves fitted neighbor queries')
   call require(all(shape(answer%embedding)==[24,2]),'functional LLE fitted neighbor width')
   if(k==2.or.k==4)then
    search=nearest_neighbors();call search%fit(sparse)
    answer=locally_linear_embedding(search,11,2,method=methods(k),eigen_solver=solvers(solver),random_state=42)
    again=locally_linear_embedding(x,11,2,method=methods(k),eigen_solver=solvers(solver),random_state=42)
    call require(maxval(abs(matmul(answer%embedding,transpose(answer%embedding))-matmul(again%embedding,transpose(again%embedding))))<1.e-9_dp,'functional LLE sparse fitted neighbors')
   end if
  end do
 end do
 call require(all(x==original),'functional LLE preserves raw input')
 print *,'functional LLE public APIs passed'
end program
