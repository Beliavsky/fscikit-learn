program reference_lbfgsb_default_driver
 use lbfgsb_module,only:setulb,lbfgsp_wp
 implicit none
 integer,parameter::dp=lbfgsp_wp,n=4,m=5
 real(dp)::point(n),lo(n),hi(n),f,g(n),wa(2*m*n+5*n+11*m*m+8*m),dsave(29),target(n),z(n)
 integer::iwa(3*n),nbd(n),isave(44),problem,bounds,norm,c,evals,steps,j
 logical::lsave(4)
 character(60)::task,csave
 character(32)::mode
 call get_command_argument(1,mode);c=0
 do norm=0,1
 do bounds=0,1
 do problem=0,2
 c=c+1;point=[-1.2_dp,1._dp,.6_dp,-.4_dp];target=[-1._dp,.3_dp,2._dp,-.5_dp]
 lo=-.75_dp;hi=.75_dp;nbd=0;if(bounds==1)nbd=2
 wa=0;dsave=0;iwa=0;isave=0;lsave=.false.;task='START';csave='';f=0;g=0;evals=0;steps=0
 do
  if(mode=='false')then
   call setulb(n,m,point,lo,hi,nbd,f,g,64._dp,1e-7_dp,wa,iwa,task,-1,csave,lsave,isave,dsave, &
     ScipyNorm=norm==1,ScipyTriangular=.false.,ScipyCholesky=.false.)
  else
   call setulb(n,m,point,lo,hi,nbd,f,g,64._dp,1e-7_dp,wa,iwa,task,-1,csave,lsave,isave,dsave,ScipyNorm=norm==1)
  end if
  if(task(:2)=='FG')then
   select case(problem)
   case(0)
    z=point-target;f=sum([1._dp,2._dp,3._dp,4._dp]*z*z);g=2*[1._dp,2._dp,3._dp,4._dp]*z
   case(1)
    f=0;g=0
    do j=1,n,2
     f=f+100*(point(j+1)-point(j)**2)**2+(1-point(j))**2
     g(j)=-400*point(j)*(point(j+1)-point(j)**2)-2*(1-point(j))
     g(j+1)=200*(point(j+1)-point(j)**2)
    end do
   case(2)
    z=point-target;f=sum(z**4+.01_dp*z*z);g=4*z**3+.02_dp*z
   end select
   evals=evals+1
   write(*,'(a,1x,i0,1x,i0,1x,*(es25.16e3,1x))')'FG',c,evals,point,f,g
  else if(task(:5)=='NEW_X')then
   steps=steps+1
   if(steps>=100.or.evals>2000)task='STOP: validation iteration limit'
  else
   exit
  end if
 end do
 write(*,'(a,1x,i0,1x,a)')'END',c,trim(task)
 end do
 end do
 end do
end program
