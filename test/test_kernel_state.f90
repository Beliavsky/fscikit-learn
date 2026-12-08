program test_kernel_state
 use sklearn_common,only:dp,require
 use sklearn_kernel_pca,only:kernel_pca
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use,intrinsic::ieee_exceptions
 implicit none
 type(kernel_pca)::model,reference
 type(legacy_random_state)::rng,expected
 type(csr_matrix)::sparse
 real(dp)::x(9,3),discard
 real(dp),allocatable::z(:,:)
 integer::solver,storage,entry,width,repeat,i,j,count,draws
 character(16),parameter::solvers(4)=[character(16)::'dense','randomized','arpack','auto']
 logical::flags(size(ieee_all)),modes(size(ieee_all)),now_flags(size(ieee_all)),now_modes(size(ieee_all))
 do j=1,3
  do i=1,9
   x(i,j)=sin(real(i*j,dp))+.1_dp*i
  end do
 end do
 sparse=csr_from_dense(x)
 do solver=1,4
  do storage=0,1
   do entry=0,1
    do width=1,2
     call rng%seed(42);call expected%seed(42)
     discard=rng%normal();discard=expected%normal()
     model=kernel_pca();model%kernel='rbf';model%gamma=.4_dp;model%random_state=173
     model%eigen_solver=solvers(solver);model%n_components=2
     if(width==2)model%n_components=12
     count=min(9,model%n_components)
     do repeat=1,2
      call ieee_set_flag(ieee_all,.false.)
      if(repeat==2)call ieee_set_flag(ieee_inexact,.true.)
      call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
      if(storage==0)then
       if(entry==0)then
        call model%fit(x,random_state=rng)
       else
        z=model%fit_transform(x,random_state=rng)
       end if
      else
       if(entry==0)then
        call model%fit(sparse,random_state=rng)
       else
        z=model%fit_transform(sparse,random_state=rng)
       end if
      end if
      call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_modes)
      call require(all(flags.eqv.now_flags).and.all(modes.eqv.now_modes),'KernelPCA preserves IEEE status')
      call require(model%random_state==173,'KernelPCA shared state preserves constructor seed')
      if(solver==2)then
       do i=1,9*(count+10)
        discard=expected%normal()
       end do
      else if(solver==3)then
       ! Includes the full-width dense fallback: Source still creates v0.
       do i=1,9
        discard=expected%uniform()
       end do
      end if
     end do
     do i=1,8
      call require(rng%normal()==expected%normal(),'KernelPCA preserves cached normal continuation')
     end do
     do i=1,8
      call require(rng%raw_uint32()==expected%raw_uint32(),'KernelPCA has exact effective-width draw budget')
     end do
    end do
   end do
  end do
 end do
 model=kernel_pca();model%kernel='rbf';model%gamma=.4_dp;model%n_components=2
 model%eigen_solver='randomized';model%random_state=42;reference=model
 call rng%seed(42);call model%fit(x,random_state=rng);call reference%fit(x)
 call require(all(model%eigenvalues_==reference%eigenvalues_),'KernelPCA fresh shared and integer starts agree')
 print *,'kernel mutable state native passed'
end program
